import { afterAll, describe, expect, it } from "bun:test";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  CLI_ARGS_FN,
  createPlugin,
  createPrereqsRoutes,
  crushProviderSource,
  providerReadiness,
} from "../index.js";
import type { VendorCliEnv } from "../vendor-cli.js";

const BIN = "/usr/bin/crush";

function host(version: string | null, present = true): VendorCliEnv {
  return {
    platform: "linux",
    env: { PATH: "/usr/bin", ANTHROPIC_API_KEY: "test-key" },
    home: "/home/u",
    execPath: "/usr/bin/bun",
    exists: (p) => present && p === BIN,
    run: () =>
      version === null
        ? { exitCode: 1, stdout: "", stderr: "boom" }
        : { exitCode: 0, stdout: `${version}\n`, stderr: "" },
  };
}

const binDir = mkdtempSync(join(tmpdir(), "crush-cli-"));
afterAll(() => rmSync(binDir, { recursive: true, force: true }));

function fakeCli(script: string): void {
  const file = join(binDir, "crush");
  writeFileSync(file, `#!/bin/sh\n${script}\n`);
  chmodSync(file, 0o755);
}

async function sendWithFakeCli(script: string) {
  fakeCli(script);
  const savedPath = process.env.PATH;
  process.env.PATH = `${binDir}:${savedPath ?? ""}`;
  try {
    const plugin = createPlugin({ name: "t", dataDir: binDir }) as unknown as {
      providers: {
        ai: {
          createSession: (
            c: Record<string, unknown>,
          ) => Promise<{ id: string }>;
          sendPrompt: (id: string, p: string) => Promise<{ content: string }>;
        };
      };
    };
    const ai = plugin.providers.ai;
    const s = await ai.createSession({
      name: "t",
      agentType: "crush",
      workingDirectory: binDir,
    });
    return await ai.sendPrompt(s.id, "hello");
  } finally {
    process.env.PATH = savedPath;
  }
}

describe("crush CLI arguments (BOFF-33913)", () => {
  it("uses crush run instead of the removed --non-interactive flag", () => {
    const base = { name: "t", agentType: "crush" };
    expect(CLI_ARGS_FN(base, "hi")).toEqual(["run", "--quiet", "--", "hi"]);
    expect(
      CLI_ARGS_FN(
        { ...base, model: "openai/gpt-5", permissionMode: "fullAuto" },
        "hi",
      ),
    ).toEqual([
      "run",
      "--quiet",
      "--model",
      "openai/gpt-5",
      "--yolo",
      "--",
      "hi",
    ]);
    expect(CLI_ARGS_FN(base, "hi")).not.toContain("--non-interactive");
  });
});

describe("crush readiness", () => {
  it("is ready when the CLI runs", async () => {
    expect(await providerReadiness(host("crush version v1.2.1"))).toMatchObject(
      {
        installed: true,
        ready: true,
      },
    );
  });

  it("runs the npm package's Node.js script on the agent's Bun without Node.js", async () => {
    const script =
      "/home/u/.bun/install/global/node_modules/@charmland/crush/run-crush.js";
    const calls: string[][] = [];
    const ready = await providerReadiness({
      ...host("crush version v1.2.1"),
      exists: (p) => p === BIN || p === "/usr/bin/bun",
      realPath: (p) => (p === BIN ? script : p),
      readHead: (p) => (p === script ? "#!/usr/bin/env node\n" : null),
      run: (cmd) => {
        calls.push(cmd);
        return { exitCode: 0, stdout: "crush version v1.2.1\n", stderr: "" };
      },
    });
    expect(ready).toMatchObject({ installed: true, ready: true });
    expect(ready.message).toBe(
      "Crush 1.2.1 (runs on the agent's Bun: Node.js 18 or newer was not found)",
    );
    expect(calls).toContainEqual(["/usr/bin/bun", script, "--version"]);
  });

  it("names the install step when the CLI is missing or broken", async () => {
    const missing = await providerReadiness(host(null, false));
    expect(missing.installed).toBe(false);
    expect(missing.nextStep).toContain("vibe ai install crush");
    const broken = await providerReadiness(host(null));
    expect(broken).toMatchObject({ installed: true, ready: false });
    expect(broken.nextStep).toBeTruthy();
  });
});

describe("crush provider readiness", () => {
  const unset = (
    env: Record<string, string> = {},
    files: Record<string, string> = {},
    platform: NodeJS.Platform = "linux",
  ): VendorCliEnv => ({
    ...host("crush version v1.2.1"),
    platform,
    env: { PATH: "/usr/bin", ...env },
    readText: (p) => files[p] ?? null,
  });

  it("is not ready without a model provider, and says how to set one up", async () => {
    const r = await providerReadiness(unset());
    expect(r).toMatchObject({ installed: true, ready: false });
    expect(r.message).toBe(
      "Crush 1.2.1 is installed but has no model provider set up.",
    );
    expect(r.nextStep).toContain("ANTHROPIC_API_KEY");
  });

  it("finds providers in the environment and in Crush's global files", () => {
    expect(crushProviderSource(unset())).toBeNull();
    expect(crushProviderSource(unset({ GITHUB_TOKEN: "t" }))).toBeNull();
    expect(crushProviderSource(unset({ OPENROUTER_API_KEY: "k" }))).toBe(
      "OPENROUTER_API_KEY",
    );
    const data = "/home/u/.local/share/crush/crush.json";
    expect(
      crushProviderSource(
        unset({}, { [data]: '{"providers":{"anthropic":{"api_key":"x"}}}' }),
      ),
    ).toBe(data);
    expect(
      crushProviderSource(unset({}, { [data]: '{"providers":{}}' })),
    ).toBeNull();
    expect(crushProviderSource(unset({}, { [data]: "{bad" }))).toBeNull();
    expect(
      crushProviderSource(
        unset(
          { XDG_CONFIG_HOME: "/cfg" },
          { "/cfg/crush/crush.json": '{"providers":{"ollama":{}}}' },
        ),
      ),
    ).toBe("/cfg/crush/crush.json");
    expect(
      crushProviderSource(
        unset(
          { CRUSH_GLOBAL_DATA: "/d" },
          { "/d/crush.json": '{"providers":{"hyper":{}}}' },
        ),
      ),
    ).toBe("/d/crush.json");
    const win = join("C:/Users/u/AppData/Local", "crush", "crush.json");
    expect(
      crushProviderSource(
        unset(
          { LOCALAPPDATA: "C:/Users/u/AppData/Local" },
          { [win]: '{"providers":{"openai":{}}}' },
          "win32",
        ),
      ),
    ).toBe(win);
  });
});

describe("crush prereq routes", () => {
  it("installs, reports a CLI still not on PATH, and explains failures", async () => {
    let installed = false;
    const ok = createPrereqsRoutes(
      () => {
        installed = true;
        return { ok: true, message: "installed", manual: "" };
      },
      () => (installed ? "1.0.0" : null),
    );
    const status = (await (
      await ok.handle(new Request("http://localhost/prereqs/status"))
    ).json()) as { satisfied: boolean; missing: unknown[] };
    expect(status.satisfied).toBe(false);
    expect(status.missing).toHaveLength(1);
    const res = (await (
      await ok.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean };
    expect(res.ok).toBe(true);
    const again = (await (
      await ok.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean };
    expect(again.ok).toBe(true);

    const lost = createPrereqsRoutes(
      () => ({ ok: true, message: "installed", manual: "" }),
      () => null,
    );
    const lostBody = (await (
      await lost.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean; errors: Array<{ message: string }> };
    expect(lostBody.ok).toBe(false);
    expect(lostBody.errors[0]?.message).toContain("still not found");

    const failing = createPrereqsRoutes(
      () => ({
        ok: false,
        message: "No installer here.",
        manual: "do it by hand",
      }),
      () => null,
    );
    const failBody = (await (
      await failing.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { errors: Array<{ message: string }> };
    expect(failBody.errors[0]?.message).toContain("No installer here.");
    expect(failBody.errors[0]?.message).toContain("do it by hand");
  });
});

describe("crush prompt errors", () => {
  it("returns the answer of a successful run", async () => {
    const r = await sendWithFakeCli("echo answer");
    expect(r.content).toBe("answer");
  });

  it("raises a failed run as an error with the next step, even with output", async () => {
    await expect(
      sendWithFakeCli("echo 'Error: no providers configured'; exit 1"),
    ).rejects.toThrow("Run `crush` once in a terminal");
  });
});

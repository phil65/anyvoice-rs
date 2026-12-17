import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { VoiceClient, splitSentences } from "./index.js";

const execFileAsync = promisify(execFile);

test("splitSentences preserves decimals, versions, URLs, and abbreviations", () => {
  const out = splitSentences(
    "Dr. Smith shipped v0.5.1 today! Visit https://example.com for 3.14 mm parts.",
    10,
  );
  assert.deepEqual(out, [
    "Dr. Smith shipped v0.5.1 today!",
    "Visit https://example.com for 3.14 mm parts.",
  ]);
});

test("VoiceClient exposes providerId and withCache", () => {
  const edge = VoiceClient.edge("en-US-EmmaMultilingualNeural");
  assert.equal(edge.providerId, "edge");
  const cached = edge.withCache(path.join(os.tmpdir(), "anyvoice-node-cache-unit"));
  assert.equal(cached.providerId, "edge");

  assert.equal(VoiceClient.openrouter({ apiKey: "test", model: "hexgrad/kokoro-82m" }).providerId, "openrouter");
  assert.equal(VoiceClient.gemini({ apiKey: "test", voice: "Kore" }).providerId, "gemini");
  assert.equal(VoiceClient.cartesia({ apiKey: "test", model: "sonic-3" }).providerId, "cartesia");
  assert.equal(VoiceClient.deepgram({ apiKey: "test", voice: "aura-2-orion-en" }).providerId, "deepgram");
});

test("the API key of the environment is not sent to a custom baseUrl", async () => {
  const seen = [];
  const server = http.createServer((req, res) => {
    seen.push(JSON.stringify(req.headers));
    res.writeHead(400).end();
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const baseUrl = `http://127.0.0.1:${server.address().port}/v1`;
  // Pass env vars to a child process so both Node and Bun populate POSIX environ for Rust's std::env::var.
  const script = `
    const assert = require("node:assert/strict");
    const { VoiceClient } = require("./index.js");
    const baseUrl = process.env.TEST_BASE_URL;
    (async () => {
      await assert.rejects(VoiceClient.openai({ baseUrl }).synthesize("hello"));
      await assert.rejects(VoiceClient.openai({ baseUrl, apiKey: "my-key" }).synthesize("hello"));
      assert.throws(() => VoiceClient.elevenlabs({ baseUrl }), /ELEVENLABS_API_KEY/);
      assert.equal(VoiceClient.elevenlabs().providerId, "elevenlabs");
    })().catch((err) => { console.error(err); process.exit(1); });
  `;
  try {
    await execFileAsync(process.execPath, ["-e", script], {
      cwd: import.meta.dirname,
      env: {
        ...process.env,
        TEST_BASE_URL: baseUrl,
        OPENAI_API_KEY: "key-from-env",
        ELEVENLABS_API_KEY: "key-from-env",
      },
    });
    assert.equal(seen.length, 2);
    assert.ok(!seen[0].includes("key-from-env"), seen[0]);
    assert.ok(seen[1].includes("Bearer my-key"), seen[1]);
  } finally {
    server.close();
  }
});

test("live Edge TTS synthesis + word timings + disk cache", { skip: process.env.ANYVOICE_LIVE !== "1" }, async () => {
  const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "anyvoice-node-live-"));
  try {
    const tts = VoiceClient.edge().withCache(cacheDir);
    const audio = await tts.synthesize("Hello from Rust-backed Node bindings.");
    assert.equal(audio.sampleRate, 24000);
    assert.equal(audio.channels, 1);
    assert.ok(audio.durationMs > 500, `expected > 500ms, got ${audio.durationMs}`);
    assert.equal(audio.wav.subarray(0, 4).toString("ascii"), "RIFF");
    assert.ok(audio.timings.length >= 4, `expected word timings, got ${audio.timings.length}`);
    assert.ok(audio.vtt.startsWith("WEBVTT"));

    const t0 = performance.now();
    const cachedAudio = await tts.synthesize("Hello from Rust-backed Node bindings.");
    const elapsed = performance.now() - t0;
    assert.equal(cachedAudio.durationMs, audio.durationMs);
    assert.ok(elapsed < 100, `expected cache hit < 100ms, took ${elapsed.toFixed(1)}ms`);
  } finally {
    fs.rmSync(cacheDir, { recursive: true, force: true });
  }
});

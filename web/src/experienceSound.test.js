import test from "node:test";
import assert from "node:assert/strict";
import { createExperienceSound } from "./experienceSound.js";

test("sound is opt-in, bounded, and releases the audio context", () => {
  const prior = globalThis.document;
  globalThis.document = { hidden: false };
  let latest;
  class Context {
    currentTime = 1;
    destination = {};
    created = 0;
    closed = false;
    constructor() {
      latest = this;
    }
    createGain() {
      return {
        gain: {
          value: 0,
          setTargetAtTime() {},
          setValueAtTime() {},
          linearRampToValueAtTime() {},
          exponentialRampToValueAtTime() {},
        },
        connect() {},
        disconnect() {},
      };
    }
    createOscillator() {
      this.created++;
      return {
        frequency: { value: 0 },
        connect() {},
        disconnect() {},
        start() {},
        stop() {},
      };
    }
    resume() {
      this.running = true;
      return Promise.resolve();
    }
    suspend() {
      this.running = false;
      return Promise.resolve();
    }
    close() {
      this.closed = true;
      return Promise.resolve();
    }
  }
  try {
    const sound = createExperienceSound(Context);
    const initial = latest.created;
    sound.tick();
    sound.navigate();
    sound.reveal("T03");
    assert.equal(latest.created, initial);
    sound.enable(true);
    sound.reveal("T06");
    assert.ok(latest.created > initial);
    for (let i = 0; i < 20; i++) sound.reveal("T03");
    assert.equal(latest.created - initial, 18);
    sound.enable(false);
    const muted = latest.created;
    sound.navigate();
    assert.equal(latest.created, muted);
    sound.enable(true);
    globalThis.document.hidden = true;
    sound.visibility();
    assert.equal(latest.running, false);
    sound.dispose();
    assert.equal(latest.closed, true);
  } finally {
    globalThis.document = prior;
  }
});

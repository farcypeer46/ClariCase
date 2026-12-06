// One audio graph, with bounded transient voices. Nothing plays before opt-in.
export function createExperienceSound(Context) {
  const ctx = new Context(),
    master = ctx.createGain(),
    pad = ctx.createGain();
  master.gain.value = 0.32;
  master.connect(ctx.destination);
  pad.gain.value = 0;
  pad.connect(master);
  const voices = new Set(),
    oscillators = [];
  [110, 164.8138, 220.35].forEach((hz, i) => {
    const osc = ctx.createOscillator(),
      gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = hz;
    gain.gain.value = 0.012 / (i + 1);
    osc.connect(gain);
    gain.connect(pad);
    osc.start();
    oscillators.push(osc);
  });
  let enabled = false,
    lastTick = 0;
  function note(hz, when, length = 0.3, level = 0.05) {
    if (!enabled || document.hidden || voices.size >= 18) return;
    const osc = ctx.createOscillator(),
      gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = hz;
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(level, when + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + length);
    osc.connect(gain);
    gain.connect(master);
    voices.add(osc);
    osc.onended = () => {
      voices.delete(osc);
      osc.disconnect();
      gain.disconnect();
    };
    osc.start(when);
    osc.stop(when + length + 0.02);
  }
  return {
    enable(value) {
      enabled = value;
      if (value) {
        ctx.resume().catch(() => {});
        pad.gain.setTargetAtTime(0.7, ctx.currentTime, 0.45);
      } else ctx.suspend().catch(() => {});
    },
    volume(value) {
      master.gain.setTargetAtTime(
        Math.max(0, Math.min(1, value)),
        ctx.currentTime,
        0.1,
      );
    },
    visibility() {
      if (document.hidden) ctx.suspend().catch(() => {});
      else if (enabled) ctx.resume().catch(() => {});
    },
    scene(workspace) {
      pad.gain.setTargetAtTime(workspace ? 0.25 : 0.7, ctx.currentTime, 0.5);
    },
    tick() {
      const now = ctx.currentTime;
      if (now - lastTick < 0.085) return;
      lastTick = now;
      note(620, 0.001 + now, 0.045, 0.019);
    },
    navigate() {
      note(330, ctx.currentTime, 0.16, 0.035);
      note(495, ctx.currentTime + 0.04, 0.22, 0.023);
    },
    reveal(team) {
      const degree =
        [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24][
          Math.max(0, Number(team?.slice(1)) - 1) % 11
        ] || 0;
      const root = 220 * 2 ** (degree / 12);
      [1, 1.5, 2].forEach((ratio, i) =>
        note(
          root * ratio,
          ctx.currentTime + i * 0.09,
          0.8 - i * 0.12,
          0.065 / (i + 1),
        ),
      );
    },
    dispose() {
      enabled = false;
      voices.forEach((o) => o.stop());
      oscillators.forEach((o) => {
        o.stop();
        o.disconnect();
      });
      master.disconnect();
      pad.disconnect();
      ctx.close().catch(() => {});
    },
  };
}

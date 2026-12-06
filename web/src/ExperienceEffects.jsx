import React, { useEffect, useRef, useState } from "react";

const GLYPHS = "01/—·ABCDEFGHIJKLMNOPQRSTUVWXYZ";
export function DecodeText({
  text,
  motion = true,
  className = "",
  duration = 460,
}) {
  const [shown, setShown] = useState(text);
  useEffect(() => {
    if (!motion) {
      setShown(text);
      return;
    }
    let frame,
      start = performance.now(),
      previous = -1;
    const tick = (now) => {
      const progress = Math.min(1, (now - start) / duration);
      const step = Math.floor((now - start) / 42);
      if (step !== previous || progress === 1) {
        previous = step;
        setShown(
          [...text]
            .map((c, i) =>
              i < progress * text.length || /\s/.test(c)
                ? c
                : GLYPHS[(i * 7 + step * 3) % GLYPHS.length],
            )
            .join(""),
        );
      }
      if (progress < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [text, motion, duration]);
  return (
    <span className={`decode-text ${className}`}>
      <span className="sr-only">{text}</span>
      <span className="decode-measure" aria-hidden="true">
        {text}
      </span>
      <span className="decode-visual" aria-hidden="true">
        {shown}
      </span>
    </span>
  );
}

export function SceneLoader({ progress, ready, degraded }) {
  const [dismissed, setDismissed] = useState(false);
  useEffect(() => {
    if (!ready) return;
    const timer = setTimeout(() => setDismissed(true), 450);
    return () => clearTimeout(timer);
  }, [ready]);
  if (dismissed) return null;
  return (
    <div className={`scene-loading ${ready ? "is-complete" : ""}`}>
      <div className="loader-track" aria-hidden="true">
        <i style={{ transform: `scaleX(${progress / 100})` }} />
      </div>
      <div
        role="progressbar"
        aria-label="Preparing the visual scene"
        aria-valuenow={progress}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <strong>
          {String(progress).padStart(2, "0")}
          <small>/100</small>
        </strong>
        <span>
          {degraded
            ? "A lighter view is ready"
            : ready
              ? "The field is ready"
              : "Gathering light. Finding form."}
        </span>
      </div>
    </div>
  );
}

export function LensCursor({ enabled }) {
  const ref = useRef(null);
  useEffect(() => {
    if (!enabled || !matchMedia("(pointer: fine)").matches) return;
    const el = ref.current;
    let frame = 0,
      x = -100,
      y = -100,
      tx = x,
      ty = y;
    const draw = () => {
      x += (tx - x) * 0.35;
      y += (ty - y) * 0.35;
      el.style.transform = `translate3d(${x}px,${y}px,0)`;
      frame =
        Math.abs(tx - x) + Math.abs(ty - y) > 0.2
          ? requestAnimationFrame(draw)
          : 0;
    };
    let idleTimer;
    const move = (e) => {
      clearTimeout(idleTimer);
      idleTimer = setTimeout(() => {
        el.dataset.active = "false";
      }, 850);
      if (e.pointerType === "touch") return;
      const editing = e.target.closest(
        "input,textarea,select,[contenteditable=true]",
      );
      const button = e.target.closest("button,a");
      el.dataset.active = editing ? "false" : "true";
      el.dataset.magnetic = button ? "true" : "false";
      if (button) {
        const r = button.getBoundingClientRect();
        tx = r.left + r.width / 2 + (e.clientX - r.left - r.width / 2) * 0.25;
        ty = r.top + r.height / 2 + (e.clientY - r.top - r.height / 2) * 0.25;
        el.style.setProperty(
          "--lens-width",
          `${Math.min(r.width + 14, 220)}px`,
        );
        el.style.setProperty("--lens-height", `${r.height + 12}px`);
      } else {
        tx = e.clientX;
        ty = e.clientY;
      }
      if (!frame) frame = requestAnimationFrame(draw);
    };
    const leave = () => {
      el.dataset.active = "false";
    };
    window.addEventListener("pointermove", move, { passive: true });
    document.addEventListener("pointerleave", leave);
    window.addEventListener("blur", leave);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(idleTimer);
      window.removeEventListener("pointermove", move);
      document.removeEventListener("pointerleave", leave);
      window.removeEventListener("blur", leave);
    };
  }, [enabled]);
  return enabled ? (
    <div ref={ref} className="lens-cursor" aria-hidden="true">
      <i />
    </div>
  ) : null;
}

// Handoff from the projected object to an actual DOM destination. The receipt
// is checked before choosing a queue row; absent rows never get a fake target.
export function ObjectHandoff({ request, onComplete }) {
  const ref = useRef(null);
  useEffect(() => {
    if (!request) return;
    let frame = 0,
      animation,
      finished = false;
    const start = performance.now();
    const finish = () => {
      if (!finished) {
        finished = true;
        onComplete();
      }
    };
    const seek = () => {
      const target = [...document.querySelectorAll("[data-case-receipt]")]
        .find((el) => el.dataset.caseReceipt === request.receipt)
        ?.querySelector(".case-team img");
      if (target && target.getBoundingClientRect().width > 0) {
        const box = target.getBoundingClientRect(),
          from = request.from;
        const el = ref.current;
        el.style.opacity = "1";
        animation = el.animate(
          [
            {
              transform: `translate3d(${from.x}px,${from.y}px,0) scale(${from.size / 80}) rotate(-8deg)`,
              opacity: 1,
            },
            {
              transform: `translate3d(${(from.x + box.x) / 2}px,${Math.min(from.y, box.y) - 70}px,0) scale(1.2) rotate(4deg)`,
              opacity: 1,
              offset: 0.5,
            },
            {
              transform: `translate3d(${box.x + box.width / 2}px,${box.y + box.height / 2}px,0) scale(${box.width / 80}) rotate(0deg)`,
              opacity: 0,
            },
          ],
          {
            duration: 850,
            easing: "cubic-bezier(.22,1,.36,1)",
            fill: "forwards",
          },
        );
        animation.finished.then(finish, finish);
      } else if (performance.now() - start < 2500)
        frame = requestAnimationFrame(seek);
      else finish();
    };
    frame = requestAnimationFrame(seek);
    return () => {
      finished = true;
      cancelAnimationFrame(frame);
      animation?.cancel();
    };
  }, [request]);
  return request ? (
    <div className="object-handoff" ref={ref} aria-hidden="true">
      <img src={request.src} alt="" />
    </div>
  ) : null;
}

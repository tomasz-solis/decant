import { useRef, useState } from "react";
import { Shown } from "./db.ts";

/** Runs one save at a time, and keeps a message to show when it fails. */
export function useTask() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const running = useRef(false);
  async function run(work: () => Promise<void>) {
    // A second tap can arrive before the button is drawn as disabled.
    if (running.current) return;
    running.current = true;
    setBusy(true);
    setError("");
    try {
      await work();
    } catch (cause) {
      console.error("Saving failed", cause);
      setError(cause instanceof Shown ? cause.message : "Not saved. Check your connection, then try again.");
    } finally {
      running.current = false;
      setBusy(false);
    }
  }
  return { busy, error, run };
}

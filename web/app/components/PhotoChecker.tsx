"use client";

import { useEffect, useRef, useState } from "react";
import { ApiUnreachableError, getHealth, predictPhoto, type Health } from "../lib/api";
import { PhotoPlate } from "./PhotoPlate";
import { VerdictPanel, type Status } from "./VerdictPanel";

const MAX_BYTES = 10 * 1024 * 1024;

export function PhotoChecker() {
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [preview, setPreview] = useState<{ url: string; name: string } | null>(null);
  const [health, setHealth] = useState<Health | "offline" | null>(null);
  const requestId = useRef(0);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth("offline"));
  }, []);

  // Free the preview's memory when it's replaced or the page closes.
  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview.url);
    };
  }, [preview]);

  async function handleFile(file: File) {
    if (!file.type.startsWith("image/") && !/\.(avif|heic|webp)$/i.test(file.name)) {
      setStatus({ kind: "error", message: "That file isn't a photo. Choose a JPG, PNG, WebP or AVIF.", unreachable: false });
      return;
    }
    if (file.size > MAX_BYTES) {
      setStatus({ kind: "error", message: "That photo is over 10 MB. Try a smaller version.", unreachable: false });
      return;
    }

    setPreview({ url: URL.createObjectURL(file), name: file.name });
    setStatus({ kind: "loading" });
    const id = ++requestId.current; // ignore answers to photos the user has since replaced

    try {
      const result = await predictPhoto(file);
      if (id === requestId.current) setStatus({ kind: "done", result });
    } catch (err) {
      if (id !== requestId.current) return;
      const unreachable = err instanceof ApiUnreachableError;
      if (unreachable) setHealth("offline");
      setStatus({ kind: "error", message: (err as Error).message, unreachable });
    }
  }

  return (
    <>
      <ModelStatus health={health} />
      <div className="mt-10 grid gap-10 md:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] md:gap-14">
        <PhotoPlate
          previewUrl={preview?.url ?? null}
          fileName={preview?.name ?? null}
          busy={status.kind === "loading"}
          onFile={handleFile}
        />
        <VerdictPanel status={status} />
      </div>
    </>
  );
}

function ModelStatus({ health }: { health: Health | "offline" | null }) {
  if (health === null) return <p className="text-sm text-stone">Checking the model server…</p>;
  if (health === "offline")
    return <p className="text-sm text-alert">Model server offline. Start it with uvicorn api.main:app --port 8000.</p>;
  if (!health.model_loaded) return <p className="text-sm text-alert">{health.error ?? "No model loaded."}</p>;

  const acc = health.model.val_accuracy;
  return (
    <p className="flex items-center gap-2 text-sm text-stone">
      <span className="h-2 w-2 rounded-full bg-spruce" aria-hidden="true" />
      Model ready{acc != null && `, ${(acc * 100).toFixed(1)}% accurate on validation photos`}
    </p>
  );
}

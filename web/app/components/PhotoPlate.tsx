"use client";

import { useRef, useState } from "react";

interface Props {
  previewUrl: string | null;
  fileName: string | null;
  busy: boolean;
  onFile: (file: File) => void;
}

/** The photo, shown like a plate in a field guide. Empty, it's the drop zone. */
export function PhotoPlate({ previewUrl, fileName, busy, onFile }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const pick = (files: FileList | null) => {
    const file = files?.[0];
    if (file) onFile(file);
  };

  return (
    <figure className="m-0">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (!busy) pick(e.dataTransfer.files);
        }}
        className={`relative flex aspect-[4/3] items-center justify-center overflow-hidden rounded-md border bg-paper transition-colors ${
          dragging ? "border-northern bg-northern/10" : previewUrl ? "border-mist" : "border-dashed border-stone/50"
        }`}
      >
        {previewUrl ? (
          // eslint-disable-next-line @next/next/no-img-element -- local preview of the user's own file
          <img src={previewUrl} alt="Your uploaded photo" className="h-full w-full object-contain" />
        ) : (
          <div className="px-6 text-center">
            <p className="font-display text-xl font-semibold">Drop a photo here</p>
            <p className="mt-1 text-stone">One animal, reasonably close, works best.</p>
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="mt-5 rounded-md bg-spruce px-5 py-2.5 font-semibold text-paper hover:bg-spruce-deep"
            >
              Choose a photo
            </button>
          </div>
        )}
      </div>

      <figcaption className="mt-3 flex items-center justify-between gap-4 text-sm text-stone">
        <span className="truncate">{fileName ?? "JPG, PNG, WebP or AVIF, up to 10 MB"}</span>
        {previewUrl && (
          <button
            type="button"
            disabled={busy}
            onClick={() => inputRef.current?.click()}
            className="shrink-0 font-semibold text-spruce underline decoration-mist underline-offset-4 hover:decoration-spruce disabled:opacity-50"
          >
            Choose another photo
          </button>
        )}
      </figcaption>

      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="sr-only"
        tabIndex={-1}
        aria-label="Choose a photo"
        onChange={(e) => {
          pick(e.target.files);
          e.target.value = ""; // allow choosing the same file again
        }}
      />
    </figure>
  );
}

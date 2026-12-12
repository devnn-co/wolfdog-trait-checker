import type { Prediction } from "../lib/api";
import { GROUPS, GROUP_ORDER } from "../lib/groups";
import { ProbabilityBars } from "./ProbabilityBars";

export type Status =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "done"; result: Prediction }
  | { kind: "error"; message: string; unreachable: boolean };

export function VerdictPanel({ status }: { status: Status }) {
  return (
    <section aria-live="polite" className="min-h-full">
      {status.kind === "idle" && <Legend />}
      {status.kind === "loading" && <Loading />}
      {status.kind === "done" && <Result result={status.result} />}
      {status.kind === "error" && <ErrorMessage message={status.message} unreachable={status.unreachable} />}
    </section>
  );
}

function Legend() {
  return (
    <div>
      <h2 className="font-display text-2xl font-semibold">What the model compares</h2>
      <ul className="mt-5 space-y-4">
        {GROUP_ORDER.map((cls) => (
          <li key={cls} className="flex gap-3">
            <span className={`mt-1.5 h-3 w-3 shrink-0 rounded-full ${GROUPS[cls].colour}`} aria-hidden="true" />
            <span>
              <span className="font-semibold">{GROUPS[cls].name}.</span>{" "}
              <span className="text-stone">{GROUPS[cls].blurb}</span>
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Loading() {
  return (
    <div>
      <p className="font-display text-2xl font-semibold">Looking at the photo…</p>
      <div className="mt-8 space-y-6" aria-hidden="true">
        {GROUP_ORDER.map((cls) => (
          <div key={cls} className="h-3 rounded-full bg-mist motion-safe:animate-pulse" />
        ))}
      </div>
    </div>
  );
}

function Result({ result }: { result: Prediction }) {
  const pct = `${Math.round(result.confidence * 100)}%`;
  const topName = GROUPS[result.top]?.name ?? result.label;

  return (
    <div>
      {result.unsure ? (
        <>
          <p className="text-stone">The model can&apos;t decide.</p>
          <p className="font-display text-[clamp(2.25rem,5vw,3.5rem)] leading-[1.05] font-semibold tracking-tight">
            Too close to call
          </p>
          <p className="mt-3 text-stone">
            Its best guess is {topName.toLowerCase()} at {pct}, which isn&apos;t enough to say. Try a clearer photo of
            one animal.
          </p>
        </>
      ) : (
        <>
          <p className="text-stone">This animal looks most like</p>
          <p className="font-display text-[clamp(2.25rem,5vw,3.5rem)] leading-[1.05] font-semibold tracking-tight">
            {GROUPS[result.top]?.verdict ?? result.label}
          </p>
          <p className="mt-3 text-stone">{pct} model confidence</p>
        </>
      )}

      <div className="mt-8">
        <ProbabilityBars probabilities={result.probabilities} top={result.top} />
      </div>
    </div>
  );
}

function ErrorMessage({ message, unreachable }: { message: string; unreachable: boolean }) {
  return (
    <div role="alert">
      <p className="font-display text-2xl font-semibold text-alert">
        {unreachable ? "The model server isn't running" : "That photo didn't work"}
      </p>
      <p className="mt-3">{message}</p>
      {unreachable && (
        <p className="mt-3 text-stone">
          Start it from the project folder with{" "}
          <code className="rounded bg-mist px-1.5 py-0.5 text-ink">uvicorn api.main:app --port 8000</code>, then try
          again.
        </p>
      )}
    </div>
  );
}

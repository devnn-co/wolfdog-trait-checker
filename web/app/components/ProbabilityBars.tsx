import type { ClassName, Probability } from "../lib/api";
import { GROUPS, GROUP_ORDER } from "../lib/groups";

/** One bar per group, always in the same order so results are easy to compare. */
export function ProbabilityBars({ probabilities, top }: { probabilities: Probability[]; top: ClassName }) {
  const byClass = new Map(probabilities.map((p) => [p.class, p.probability]));

  return (
    <ul className="space-y-4" aria-label="How closely the photo matches each group">
      {GROUP_ORDER.map((cls) => {
        const p = byClass.get(cls) ?? 0;
        const pct = Math.round(p * 1000) / 10;
        const isTop = cls === top;
        return (
          <li key={cls}>
            <div className="mb-1.5 flex items-baseline justify-between gap-4">
              <span className={isTop ? "font-semibold" : "text-stone"}>{GROUPS[cls].name}</span>
              <span className={`tabular-nums ${isTop ? "font-semibold" : "text-stone"}`}>{pct.toFixed(1)}%</span>
            </div>
            <div className="h-3 overflow-hidden rounded-full bg-mist" aria-hidden="true">
              <div
                className={`bar-fill h-full rounded-full ${GROUPS[cls].colour}`}
                style={{ width: `${Math.max(pct, 0.5)}%` }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

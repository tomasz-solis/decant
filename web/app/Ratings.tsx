import { record, replay } from "./expect.ts";
import type { Bottle, Wine } from "./match.ts";

/** The parts that are known, with commas between them. */
export const line = (...parts: (string | null)[]) => parts.filter(Boolean).join(", ");

/** Lets a word too long for a shelf label break in the middle, with a hyphen. */
export const hyphenated = (text: string) => text.replace(/\p{L}{15,}/gu, (word) => {
  const middle = Math.ceil(word.length / 2);
  return `${word.slice(0, middle)}\u00AD${word.slice(middle)}`;
});

export const COMPARED = { better: "Better", same: "About the same", worse: "Not as good" };

/** The rating of one bottle. */
export function Score({ bottle: { color, rating } }: { bottle: Bottle }) {
  return (
    <p className="rating" data-wine={color ?? undefined}>
      {rating ? (
        <>
          <b>
            {rating.score}
            <span className="unseen"> out of 10</span>
          </b>{" "}
          {rating.liked ? "Liked" : "Not liked"}
        </>
      ) : (
        "Not rated"
      )}
    </p>
  );
}

/** What the wine usually smells and tastes like, as far as it is known. */
export function Notes({ wine }: { wine: Wine }) {
  const known = Object.entries({ Smell: wine.smell, Taste: wine.taste, Body: wine.body }).filter(([, text]) => text);
  if (!known.length) return null;
  return (
    <dl className="notes">
      {known.map(([name, text]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>{text}</dd>
        </div>
      ))}
    </dl>
  );
}

/** The score you are likely to give, and how good these guesses have been so far. */
export function Expected({ wine, cellar }: { wine: Wine; cellar: Bottle[] }) {
  const { checked, expect, missing } = replay(cellar);
  const expected = expect(wine);
  if (expected === null) {
    return <p>Rate {missing} more {missing === 1 ? "wine" : "wines"} to see an expected score.</p>;
  }
  const past = record(checked);
  return (
    <>
      <h2>Expected score</h2>
      <p className="rating">
        <b>
          {expected.toFixed(1)}
          <span className="unseen"> out of 10</span>
        </b>{" "}
        {past && `Usually off by ${past.miss.toFixed(1)}`}
      </p>
      {past && past.miss >= past.averageMiss && <p>Still learning. Guessing your average would be as good.</p>}
    </>
  );
}

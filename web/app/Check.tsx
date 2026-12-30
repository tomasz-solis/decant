"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { BLANK, Drawing, Shelf } from "./Drawing.tsx";
import { owned } from "./changes.ts";
import { Shown } from "./db.ts";
import { compared } from "./expect.ts";
import { closest, hadBefore, title, type Bottle, type Wine } from "./match.ts";
import { Expected, line, Notes, Score } from "./Ratings.tsx";
import { SHOP } from "./sample.ts";
import { Foot, useCellar } from "./Store.tsx";
import { useTask } from "./useTask.ts";
import { WineForm } from "./WineForm.tsx";

const CHOICES = {
  buy: { label: "Buy", done: "Bought. It is on your list to rate." },
  later: { label: "Save for later", done: "Saved for later. It is in your cellar." },
  skip: { label: "Skip", done: "Skipped." },
};
type Choice = keyof typeof CHOICES;

type View =
  | { at: "ask"; error?: string }
  | { at: "looking" }
  // The cellar as it was before you chose, which the screen keeps showing.
  | { at: "found"; wine: Wine; before: Bottle[]; fixed?: boolean; choice?: Choice; undo?: () => Promise<void> }
  | { at: "fix"; wine: Wine; before: Bottle[]; fixed?: boolean };

const month = new Intl.DateTimeFormat("en-GB", { month: "long", year: "numeric", timeZone: "UTC" });
const list = new Intl.ListFormat("en-GB");

/** Check a wine in the shop: photo or name in, your own history out, then buy, save or skip. */
export function Check() {
  const { cellar, email, lookUp, buy, save } = useCellar();
  const { busy, error: unsaved, run } = useTask();
  const [view, setView] = useState<View>({ at: "ask" });
  const [name, setName] = useState("");
  const [photo, setPhoto] = useState<string | null>(null);
  const lookup = useRef(0);
  const field = useRef<HTMLInputElement>(null);
  const focus = useRef<HTMLHeadingElement>(null);
  const toField = useRef(false);

  // Each step replaces the last one, so keyboard and screen-reader users are taken to it.
  const step = view.at === "found" && view.choice ? "decided" : view.at;
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    if (toField.current) field.current?.focus();
    else focus.current?.focus();
    toField.current = false;
  }, [step]);

  useEffect(() => () => {
    if (photo) URL.revokeObjectURL(photo);
  }, [photo]);

  async function check(query: { name: string } | { photo: File }) {
    const id = ++lookup.current;
    setPhoto("photo" in query ? URL.createObjectURL(query.photo) : null);
    setView({ at: "looking" });
    const failed = (error: string) => {
      toField.current = true;
      setView({ at: "ask", error });
    };
    try {
      const wine = await lookUp(query);
      if (id !== lookup.current) return;
      if (wine) setView({ at: "found", wine, before: cellar });
      else if ("photo" in query) failed("Couldn't read this label. Take another photo, or type the name.");
      else failed(`No wine found for "${query.name}". Check the spelling, or add the producer.`);
    } catch (cause) {
      if (id !== lookup.current) return;
      failed(
        cause instanceof Shown ? cause.message : "Couldn't check this wine. Check your connection, then try again.",
      );
    }
  }

  function ask(keepName: boolean) {
    lookup.current++;
    setPhoto(null);
    if (!keepName) setName("");
    toField.current = keepName;
    setView({ at: "ask" });
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    const typed = name.trim();
    if (typed) return void check({ name: typed });
    setView({ at: "ask", error: "Type a wine's name first." });
    field.current?.focus();
  }

  if (view.at === "looking") {
    return (
      <section key="looking" className="stage" aria-busy="true">
        <div className="story">
          <Drawing wine={BLANK} photo={photo} />
          <h1 ref={focus} tabIndex={-1}>
            {photo ? "Reading the label" : "Looking it up"}
          </h1>
        </div>
        <button type="button" onClick={() => ask(true)}>
          Cancel
        </button>
      </section>
    );
  }

  if (view.at === "fix") {
    return (
      <WineForm
        wine={view.wine}
        action="Use these details"
        onBack={() => setView({ ...view, at: "found" })}
        onSave={async (wine) => setView({ ...view, at: "found", wine, fixed: true })}
      />
    );
  }

  if (view.at === "found") {
    const { wine, before, fixed, choice, undo } = view;
    const failure = unsaved && (
      <p className="error" role="alert">
        {unsaved}
      </p>
    );
    return (
      <section key="found" className="scene stage" data-wine={wine.color ?? undefined}>
        <div className="story">
          <Drawing wine={wine} photo={photo} />
          <h1 ref={choice ? undefined : focus} tabIndex={-1}>
            {title(wine)}
          </h1>
          <Verdict wine={wine} cellar={before} />
          <p>
            {wine.producer}
            <br />
            {line(wine.color, wine.region, wine.grape)}
          </p>
          <Notes wine={wine} />
          {email !== null && !("id" in wine) && !fixed && <p>AI filled this in. Check it against the label.</p>}
          <History wine={wine} cellar={before} />
          {/* A wine from your cellar is corrected on the Cellar screen. */}
          {!choice && !("id" in wine) && (
            <button type="button" className="plain" onClick={() => setView({ at: "fix", wine, before, fixed })}>
              Correct the details
            </button>
          )}
          {!choice && (
            <button type="button" className="plain" onClick={() => ask(true)}>
              Wrong wine? Type its name
            </button>
          )}
        </div>
        {choice ? (
          <div className="actions">
            <h2 ref={focus} tabIndex={-1}>
              {CHOICES[choice].done}
            </h2>
            <button type="button" className="main" onClick={() => ask(false)}>
              Check another wine
            </button>
            <button
              type="button"
              aria-disabled={busy}
              onClick={() =>
                void run(async () => {
                  await undo?.();
                  setView({ at: "found", wine, before, fixed });
                })
              }
            >
              Undo
            </button>
            {failure}
          </div>
        ) : (
          <div className="actions">
            {failure}
            {(Object.keys(CHOICES) as Choice[]).map((key) => (
              <button
                key={key}
                type="button"
                className={key === "buy" ? "main" : undefined}
                aria-disabled={busy}
                onClick={() =>
                  void run(async () => {
                    const undo = key === "buy" ? await buy(wine) : key === "later" ? await save(wine) : undefined;
                    setView({ at: "found", wine, before, fixed, choice: key, undo });
                  })
                }
              >
                {CHOICES[key].label}
              </button>
            ))}
          </div>
        )}
      </section>
    );
  }

  return (
    <section key="ask" className="ask">
      <Shelf wines={cellar} />
      <h1 ref={focus} tabIndex={-1}>
        Check a wine
      </h1>
      <label className="camera">
        <input
          type="file"
          accept="image/*"
          capture="environment"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void check({ photo: file });
          }}
        />
        <span className="narrow">Take a photo of the label</span>
        <span className="roomy">Choose a photo of the label</span>
      </label>
      <form onSubmit={submit} noValidate>
        <label htmlFor="name">Or type the name</label>
        <div className="search">
          <input
            id="name"
            ref={field}
            value={name}
            onChange={(event) => setName(event.target.value)}
            enterKeyHint="search"
            autoComplete="off"
            maxLength={120}
            aria-invalid={Boolean(view.error)}
            aria-describedby={view.error ? "error" : undefined}
          />
          <button type="submit">Check</button>
        </div>
        {view.error && (
          <p id="error" className="error" role="alert">
            {view.error}
          </p>
        )}
      </form>
      <Foot>
        <h2>Sample version</h2>
        <p>
          The wines are made up, and what you do lasts until you reload the page. Any photo gives the same wine, and it
          stays on your phone. Try these:
        </p>
        <ul>
          {SHOP.map((wine) => (
            <li key={wine.name}>
              <button type="button" onClick={() => void check({ name: wine.name })}>
                {wine.name}
              </button>
            </li>
          ))}
        </ul>
      </Foot>
    </section>
  );
}

const sameYear = (had: Bottle, wine: Wine) => had.vintage === wine.vintage || had.vintage === null;

/** The number you came for: your own score if you had this wine, otherwise the one to expect. */
function Verdict({ wine, cellar }: { wine: Wine; cellar: Bottle[] }) {
  const had = hadBefore(wine, cellar.filter(owned));
  if (!had?.rating || !sameYear(had, wine)) {
    return (
      <div className="verdict">
        <Expected wine={wine} cellar={cellar} />
      </div>
    );
  }
  const outcome = compared(had, cellar);
  return (
    <div className="verdict">
      <h2>You had this wine</h2>
      <Score bottle={had} />
      <p>{month.format(new Date(had.rating.date))}</p>
      {outcome && <p>{outcome}</p>}
    </div>
  );
}

/** What your own bottles say about this wine. */
function History({ wine, cellar }: { wine: Wine; cellar: Bottle[] }) {
  const had = hadBefore(wine, cellar.filter(owned));
  if (had) {
    // The score of this very wine is already at the top.
    if (had.rating && sameYear(had, wine)) return null;
    return (
      <div className="history">
        <h2>
          {had.rating ? "You had" : "You already have"} {sameYear(had, wine) ? "this wine" : `the ${had.vintage}`}
        </h2>
        {had.rating ? <Score bottle={had} /> : <p>You haven&apos;t rated it yet.</p>}
        {had.rating && <p>{month.format(new Date(had.rating.date))}</p>}
      </div>
    );
  }

  const seen = hadBefore(wine, cellar);
  const heading = seen && seen.vintage === wine.vintage ? "On your saved list" : "New to you";
  const near = closest(wine, cellar);
  if (!near.length) {
    return (
      <div className="history">
        <h2>{heading}</h2>
        <p>You haven&apos;t rated a similar bottle yet, so this one would be a first.</p>
      </div>
    );
  }
  const liked = near.filter((close) => close.rating.liked).length;
  return (
    <div className="history">
      <h2>{heading}</h2>
      <p>
        {near.length === 1
          ? `You ${liked ? "liked" : "didn't like"} the closest bottle you have rated.`
          : `You liked ${liked} of the ${near.length} closest bottles you have rated.`}
      </p>
      <ul className="near">
        {near.map(({ bottle, shared }) => (
          <li key={bottle.id}>
            <Drawing wine={bottle} score={bottle.rating?.score} />
            <div>
              <h3>{title(bottle)}</h3>
              <p>Same {list.format(shared)}</p>
            </div>
            <Score bottle={bottle} />
          </li>
        ))}
      </ul>
    </div>
  );
}

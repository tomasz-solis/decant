"use client";

import Link from "next/link";
import { useState, type FormEvent } from "react";
import { Drawing, Edge } from "../Drawing.tsx";
import { lastSimilar, toRate } from "../changes.ts";
import { compared } from "../expect.ts";
import { title, type Bottle, type Rating } from "../match.ts";
import { COMPARED, hyphenated, Score } from "../Ratings.tsx";
import { Foot, useCellar } from "../Store.tsx";
import { useTask } from "../useTask.ts";

const SCORES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const TAGS = ["Great value", "Fresh", "Fruity", "Smooth", "Too sour", "Too sweet", "Too heavy", "Overpriced"];

type View = { at: "list"; moved?: boolean } | { at: "form" | "saved"; id: number };

// Each step replaces the last one, so keyboard and screen-reader users are taken to its heading.
const takeFocus = (heading: HTMLElement | null) => heading?.focus();

/** Rate a bottle in a few taps. Everything starts blank, and nothing hints at an answer. */
export function Rate() {
  const { cellar, rate } = useCellar();
  const [view, setView] = useState<View>({ at: "list" });
  const waiting = toRate(cellar);
  const toList = () => setView({ at: "list", moved: true });
  const bottle = view.at === "list" ? undefined : cellar.find((one) => one.id === view.id);

  if (view.at === "form" && bottle) {
    return (
      <Form
        key={bottle.id}
        bottle={bottle}
        similar={lastSimilar(bottle, cellar)}
        onBack={toList}
        onSave={async (rating) => {
          await rate(bottle, rating);
          setView({ at: "saved", id: bottle.id });
        }}
      />
    );
  }

  if (view.at === "saved" && bottle) {
    const next = waiting[0];
    const outcome = compared(bottle, cellar);
    return (
      <section key="saved" className="scene stage" data-wine={bottle.color ?? undefined}>
        <div className="story">
          <Drawing wine={bottle} score={bottle.rating?.score} />
          <h1 ref={takeFocus} tabIndex={-1}>
            Rating saved
          </h1>
          <div className="history verdict">
            <h2>{title(bottle)}</h2>
            <Score bottle={bottle} />
            {outcome && <p>{outcome} The next guess learns from it.</p>}
          </div>
          <button type="button" className="plain" onClick={() => setView({ at: "form", id: bottle.id })}>
            Change the rating
          </button>
        </div>
        <div className="actions">
          {next ? (
            <>
              <button type="button" className="main" onClick={() => setView({ at: "form", id: next.id })}>
                Rate {title(next)}
              </button>
              <button type="button" className="wide" onClick={toList}>
                Stop for now
              </button>
            </>
          ) : (
            <button type="button" className="main" onClick={toList}>
              Done
            </button>
          )}
        </div>
      </section>
    );
  }

  return (
    <section key="list">
      <h1 ref={view.at === "list" && view.moved ? takeFocus : undefined} tabIndex={-1}>
        {waiting.length ? "Wines to rate" : "Nothing to rate"}
      </h1>
      {waiting.length ? (
        <ul className="bottles">
          {waiting.map((one) => (
            <li key={one.id}>
              <button type="button" onClick={() => setView({ at: "form", id: one.id })}>
                <Drawing wine={one} />
                <Edge wine={one} />
                <span>
                  <strong>{hyphenated(title(one))}</strong>
                  <small>{one.producer}</small>
                </span>
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p>
          When you buy a wine on the <Link href="/">Check</Link> screen, it waits here until you have tasted it.
        </p>
      )}
      <Foot>
        <h2>Sample version</h2>
        <p>The wines are made up. What you rate lasts until you reload or close the page.</p>
      </Foot>
    </section>
  );
}

/** The questions about one bottle. The Cellar screen uses them too. */
export function Form(props: {
  bottle: Bottle;
  similar: Bottle | null;
  onBack: () => void;
  onSave: (rating: Rating) => Promise<void>;
}) {
  const { bottle, similar } = props;
  const { busy, error, run } = useTask();
  // A bottle bought again starts blank. Only "Change the rating" brings the answers back.
  // Kept from the start, because the bottle changes once the rating is saved.
  const [before] = useState(bottle.waits ? null : bottle.rating);
  const [whole, setWhole] = useState(before ? Math.floor(before.score) : null);
  const [half, setHalf] = useState(before ? before.score % 1 !== 0 : false);
  const [liked, setLiked] = useState(before?.liked ?? null);
  const [compared, setCompared] = useState(
    // An answer only holds for the bottle it was given about.
    before?.compared && before.compared.id === similar?.id ? before.compared.result : null,
  );
  const [tags, setTags] = useState(before?.tags ?? []);
  const [tried, setTried] = useState(false);

  function submit(event: FormEvent) {
    event.preventDefault();
    if (whole === null || liked === null) {
      setTried(true);
      document.getElementsByName(whole === null ? "score" : "liked")[0]?.focus();
      return;
    }
    const rating: Rating = {
      score: whole + (half ? 0.5 : 0),
      liked,
      tags,
      compared: similar && compared ? { id: similar.id, result: compared } : undefined,
      date: before?.date ?? new Intl.DateTimeFormat("sv-SE").format(new Date()),
    };
    void run(() => props.onSave(rating));
  }

  return (
    <form className="rate scene" data-wine={bottle.color ?? undefined} onSubmit={submit} noValidate>
      <div className="story short">
        <Drawing wine={bottle} />
        <h1 ref={takeFocus} tabIndex={-1}>
          {title(bottle)}
        </h1>
        <p>{bottle.producer}</p>
      </div>

      <fieldset aria-describedby={tried && whole === null ? "no-score" : undefined}>
        <legend>Your score, from 1 to 10</legend>
        <div className="scores">
          {SCORES.map((score) => (
            <label key={score} className="pick">
              <input
                type="radio"
                name="score"
                checked={whole === score}
                onChange={() => {
                  setWhole(score);
                  setHalf(false);
                }}
              />
              {score}
            </label>
          ))}
        </div>
        {whole !== null && whole < 10 && (
          <label className="pick half">
            <input type="checkbox" checked={half} onChange={() => setHalf(!half)} />
            Make it {whole}.5
          </label>
        )}
        {tried && whole === null && (
          <p id="no-score" className="error" role="alert">
            Choose a score.
          </p>
        )}
      </fieldset>

      <fieldset aria-describedby={tried && liked === null ? "no-liked" : undefined}>
        <legend>Did you like it?</legend>
        <div className="pair">
          {[true, false].map((answer) => (
            <label key={String(answer)} className="pick">
              <input type="radio" name="liked" checked={liked === answer} onChange={() => setLiked(answer)} />
              {answer ? "Yes" : "No"}
            </label>
          ))}
        </div>
        {tried && liked === null && (
          <p id="no-liked" className="error" role="alert">
            Choose Yes or No.
          </p>
        )}
      </fieldset>

      {similar && (
        <fieldset>
          <legend>
            Compared with {title(similar)} <small>Optional</small>
          </legend>
          <div className="tags">
            {(Object.keys(COMPARED) as (keyof typeof COMPARED)[]).map((key) => (
              // Checkboxes, so an answer can be taken back.
              <label key={key} className="pick">
                <input
                  type="checkbox"
                  checked={compared === key}
                  onChange={() => setCompared(compared === key ? null : key)}
                />
                {COMPARED[key]}
              </label>
            ))}
          </div>
        </fieldset>
      )}

      <fieldset>
        <legend>
          What stood out? <small>Optional</small>
        </legend>
        <div className="tags">
          {TAGS.map((tag) => (
            <label key={tag} className="pick">
              <input
                type="checkbox"
                checked={tags.includes(tag)}
                onChange={() => setTags(tags.includes(tag) ? tags.filter((one) => one !== tag) : [...tags, tag])}
              />
              {tag}
            </label>
          ))}
        </div>
      </fieldset>

      <button type="button" className="plain" onClick={props.onBack}>
        Back without saving
      </button>
      <div className="actions">
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button type="submit" className="main" aria-disabled={busy}>
          {busy ? "Saving" : "Save rating"}
        </button>
      </div>
    </form>
  );
}

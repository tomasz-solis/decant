"use client";

import Link from "next/link";
import { useState } from "react";
import { Drawing, Edge } from "../Drawing.tsx";
import { compared } from "../expect.ts";
import { bestFirst, lastSimilar, owned, search, toRate } from "../changes.ts";
import { title, type Bottle } from "../match.ts";
import { COMPARED, Expected, hyphenated, line, Notes, Score } from "../Ratings.tsx";
import { Form } from "../rate/Rate.tsx";
import { Foot, useCellar } from "../Store.tsx";
import { useTask } from "../useTask.ts";
import { WineForm } from "../WineForm.tsx";

const LISTS = { all: "Bottles", rate: "To rate", saved: "Saved" };
type List = keyof typeof LISTS;

const day = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const takeFocus = (element: HTMLElement | null) => element?.focus();
/** Opening a wine beside the shelves makes them narrower, which can move its bottle out of sight. */
const keepInSight = (row: HTMLElement | null) => {
  if (matchMedia("(min-width: 64rem)").matches) row?.scrollIntoView({ block: "nearest" });
};

/** Everything you had, still have to rate, or want to buy. */
export function Cellar() {
  const { cellar, buy, unsave, correct, rate } = useCellar();
  const { busy, error, run } = useTask();
  const [list, setList] = useState<List>("all");
  const [text, setText] = useState("");
  const [open, setOpen] = useState<number | null>(null);
  const [form, setForm] = useState<{ id: number; asks: "rating" | "details" } | null>(null);
  const [back, setBack] = useState<"row" | "heading" | null>(null);
  const [said, setSaid] = useState("");

  const lists: Record<List, Bottle[]> = {
    all: cellar.filter(owned),
    rate: toRate(cellar),
    saved: cellar.filter((bottle) => bottle.saved),
  };
  const found = bestFirst(search(text, lists[list]));

  const chosen = cellar.find((bottle) => bottle.id === form?.id);
  if (chosen) {
    const done = (message: string) => {
      setForm(null);
      setBack("row");
      setSaid(message);
    };
    if (form?.asks === "details") {
      return (
        <WineForm
          key={chosen.id}
          wine={chosen}
          action="Save details"
          onBack={() => done("")}
          onSave={async (wine) => {
            await correct(chosen.id, wine);
            // The new name may no longer match the search.
            setText("");
            done("Details saved.");
          }}
        />
      );
    }
    return (
      <Form
        key={chosen.id}
        bottle={chosen}
        similar={lastSimilar(chosen, cellar)}
        onBack={() => done("")}
        onSave={async (rating) => {
          await rate(chosen, rating);
          // A rated bottle leaves the list to rate, so go where it can be seen.
          setList("all");
          setText("");
          done("Rating saved.");
        }}
      />
    );
  }

  /** The row disappears, so focus goes to the heading and a message says what happened. */
  const change = (write: () => Promise<unknown>, message: string) =>
    run(async () => {
      await write();
      setOpen(null);
      setBack("heading");
      setSaid(message);
    });

  /** A new list or search makes the last message out of date. */
  const show = (choose: () => void) => {
    setSaid("");
    setBack(null);
    choose();
  };

  const missed = found.length === 0 && lists[list].length > 0;

  const row = (bottle: Bottle) => {
    const isOpen = open === bottle.id;
    return (
      <li key={bottle.id} ref={isOpen ? keepInSight : undefined} className={isOpen ? "open" : undefined} data-wine={isOpen && bottle.color ? bottle.color : undefined}>
        <button
          type="button"
          ref={back === "row" && isOpen ? takeFocus : undefined}
          aria-expanded={isOpen}
          onClick={() => {
            setBack(null);
            setSaid("");
            setOpen(isOpen ? null : bottle.id);
          }}
        >
          <Drawing wine={bottle} score={scoreOf(bottle)} />
          <Edge wine={bottle} />
          <span>
            <strong>{hyphenated(title(bottle))}</strong>
            <small>
              {bottle.producer}
              {isOpen && bottle.region && <span className="narrow">{bottle.producer && ", "}{bottle.region}</span>}
            </small>
            <Mark bottle={bottle} />
          </span>
        </button>
        {isOpen && (
          <div className="more">
            {/* On a wide screen this stands beside the shelves, so it repeats which wine it is. */}
            <div className="beside">
              <button
                type="button"
                className="plain"
                onClick={(event) => {
                  event.currentTarget.closest("li")?.querySelector("button")?.focus();
                  setSaid("");
                  setOpen(null);
                }}
              >
                Close
              </button>
              <Drawing wine={bottle} score={scoreOf(bottle)} />
              <h2>{hyphenated(title(bottle))}</h2>
              <p>{line(bottle.producer, bottle.region)}</p>
            </div>
            {owned(bottle) && <Score bottle={bottle} />}
            {/* A bottle that waits shows no guess, so the guess cannot steer your score. */}
            {!owned(bottle) && <Expected wine={bottle} cellar={cellar} />}
            <Details bottle={bottle} cellar={cellar} />
            <Notes wine={bottle} />
            <div className="tags">
              {bottle.saved && (
                <button
                  type="button"
                  className="main"
                  aria-disabled={busy}
                  onClick={() => void change(() => buy(bottle), `${title(bottle)} is bought. It is on your list to rate.`)}
                >
                  Mark as bought
                </button>
              )}
              {owned(bottle) && (
                <button type="button" className={bottle.waits ? "main" : undefined} onClick={() => setForm({ id: bottle.id, asks: "rating" })}>
                  {bottle.waits ? "Rate it" : "Change the rating"}
                </button>
              )}
              {bottle.saved && (
                <button
                  type="button"
                  aria-disabled={busy}
                  onClick={() => void change(() => unsave(bottle.id), `${title(bottle)} is off the saved list.`)}
                >
                  Remove
                </button>
              )}
              <button type="button" onClick={() => setForm({ id: bottle.id, asks: "details" })}>
                Correct the details
              </button>
            </div>
            {error && (
              <p className="error" role="alert">
                {error}
              </p>
            )}
          </div>
        )}
      </li>
    );
  };

  return (
    <section className="cellar">
      <h1 ref={back === "heading" ? takeFocus : undefined} tabIndex={-1}>
        Cellar
      </h1>
      <div className="controls">
        <Choice label="List" name="list" value={list} options={LISTS} onChange={(key) => show(() => setList(key))} />
        <label htmlFor="find">Search</label>
        <input
          id="find"
          type="search"
          value={text}
          onChange={(event) => show(() => setText(event.target.value))}
          autoComplete="off"
          maxLength={120}
        />
      </div>
      <p role="status" className="when">
        {said || (missed ? `Nothing in this list matches "${text.trim()}".` : summary(found.length, list))}
      </p>
      {found.length > 0 ? (
        <ul className="bottles">{found.map(row)}</ul>
      ) : missed ? (
        <button type="button" className="plain" onClick={() => setText("")}>
          Clear the search
        </button>
      ) : (
        <Empty list={list} />
      )}
      <Foot>
        <h2>Sample version</h2>
        <p>The wines are made up. What you change lasts until you reload or close the page.</p>
      </Foot>
    </section>
  );
}

const summary = (count: number, list: List) => {
  if (!count) return "";
  const bottles = `${count} ${count === 1 ? "wine" : "wines"}`;
  return count > 1 && list === "all" ? `${bottles}, best rated first` : bottles;
};

/** A row of radio buttons that looks like a switch. */
function Choice<Key extends string>(props: {
  label: string;
  name: string;
  value: Key;
  options: Record<Key, string>;
  onChange: (key: Key) => void;
}) {
  return (
    <fieldset className="switch">
      <legend className="unseen">{props.label}</legend>
      {(Object.keys(props.options) as Key[]).map((key) => (
        <label key={key} className="pick">
          <input type="radio" name={props.name} checked={props.value === key} onChange={() => props.onChange(key)} />
          {props.options[key]}
        </label>
      ))}
    </fieldset>
  );
}

/** The score that may be shown on the label, if there is one. */
const scoreOf = (bottle: Bottle) => (bottle.waits ? null : (bottle.rating?.score ?? null));

/** Why a label has no score. A score is on the drawing, so it is only read out here. */
function Mark({ bottle }: { bottle: Bottle }) {
  const score = scoreOf(bottle);
  if (score !== null) return <span className="unseen">{score} out of 10</span>;
  return <em>{bottle.waits ? "To rate" : "Not tried"}</em>;
}

function Details({ bottle, cellar }: { bottle: Bottle; cellar: Bottle[] }) {
  const { rating } = bottle;
  const outcome = compared(bottle, cellar);
  const other = cellar.find((one) => one.id === rating?.compared?.id);
  return (
    <>
      {rating && <p>You rated it on {day.format(new Date(rating.date))}.</p>}
      {outcome && <p>{outcome}</p>}
      {rating?.compared && other && (
        <p>
          {COMPARED[rating.compared.result]} {rating.compared.result === "better" ? "than" : "as"} {title(other)}.
        </p>
      )}
      {rating?.tags && rating.tags.length > 0 && <p>What stood out: {rating.tags.join(", ")}</p>}
      <p>{line(bottle.color, bottle.grape)}</p>
    </>
  );
}

function Empty({ list }: { list: List }) {
  if (list === "rate") return <p>You have rated every wine you bought.</p>;
  return (
    <p>
      {list === "saved" ? "Nothing saved. " : "No bottles yet. "}
      <Link href="/">Check</Link> a wine, then tap {list === "saved" ? "Save for later" : "Buy"}.
    </p>
  );
}

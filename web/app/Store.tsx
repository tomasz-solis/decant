"use client";

import { createClient, type SupabaseClient, type User } from "@supabase/supabase-js";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { BLANK, Drawing } from "./Drawing.tsx";
import * as changes from "./changes.ts";
import * as db from "./db.ts";
import { lookUp } from "./lookUp.ts";
import type { Bottle, Rating, Wine } from "./match.ts";
import * as sample from "./sample.ts";
import { SignIn } from "./SignIn.tsx";

type Undo = () => Promise<void>;

/** What the screens can do. The sample and the real cellar offer the same. */
type Store = {
  cellar: Bottle[];
  /** Who is signed in, or null for the sample. */
  email: string | null;
  lookUp: (query: { name: string } | { photo: File }) => Promise<Wine | null>;
  buy: (wine: Wine) => Promise<Undo>;
  save: (wine: Wine) => Promise<Undo>;
  unsave: (id: number) => Promise<void>;
  correct: (id: number, wine: Wine) => Promise<void>;
  rate: (bottle: Bottle, rating: Rating) => Promise<void>;
  signOut: () => Promise<void>;
};
const Context = createContext<Store | null>(null);

export function useCellar(): Store {
  const store = useContext(Context);
  if (!store) throw new Error("useCellar needs CellarProvider above it.");
  return store;
}

const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
const key = process.env.NEXT_PUBLIC_SUPABASE_KEY;

/** Gives the screens the real cellar when a database is set, and made-up wines otherwise. */
export function CellarProvider({ children }: { children: ReactNode }) {
  return url && key ? <Real url={url} apiKey={key}>{children}</Real> : <Sample>{children}</Sample>;
}

/** Made-up wines, kept in memory, so a reload starts again. */
function Sample({ children }: { children: ReactNode }) {
  const [cellar, setCellar] = useState(sample.CELLAR);
  const change = async (next: Bottle[]) => {
    setCellar(next);
    return async () => setCellar(cellar);
  };
  const store: Store = {
    cellar,
    email: null,
    lookUp: sample.lookUp,
    buy: (wine) => change(changes.buy(wine, cellar)),
    save: (wine) => change(changes.save(wine, cellar)),
    unsave: async (id) => setCellar(changes.unsave(id, cellar)),
    correct: async (id, wine) => setCellar(changes.correct(id, wine, cellar)),
    rate: async (bottle, rating) => setCellar(changes.rate(bottle.id, rating, cellar)),
    signOut: async () => {},
  };
  return <Frame store={store}>{children}</Frame>;
}

function Real({ url, apiKey, children }: { url: string; apiKey: string; children: ReactNode }) {
  const [sb] = useState(() => createClient(url, apiKey, { auth: { detectSessionInUrl: false } }));
  // undefined until the browser has been asked whether someone is still signed in.
  const [user, setUser] = useState<User | null>();
  useEffect(() => {
    const { data } = sb.auth.onAuthStateChange((_event, session) => setUser(session?.user ?? null));
    return () => data.subscription.unsubscribe();
  }, [sb]);

  if (user === undefined) return <Frame><Loading /></Frame>;
  if (user === null) return <Frame><SignIn sb={sb} /></Frame>;
  // The key drops the last person's wines from memory when someone else signs in.
  return (
    <SignedIn key={user.id} sb={sb} id={user.id} email={user.email ?? ""}>
      {children}
    </SignedIn>
  );
}

let turns = 0;
type Latest = { turn: number; loaded: db.Loaded | null; failure: string | null };

function SignedIn({ sb, id, email, children }: { sb: SupabaseClient; id: string; email: string; children: ReactNode }) {
  const [{ loaded, failure }, setState] = useState<Latest>({ turn: 0, loaded: null, failure: null });

  /** Loads the cellar. An older answer never replaces a newer one. */
  const refresh = useCallback(
    async (quiet = false) => {
      const turn = ++turns;
      try {
        const next = await db.load(sb, id);
        setState((was) => (was.turn > turn ? was : { turn, loaded: next, failure: null }));
      } catch (error) {
        console.error("Loading the cellar failed", error);
        if (quiet) return;
        const failure = error instanceof db.Shown ? error.message : "Couldn't load your cellar. Check your connection.";
        setState((was) => (was.turn > turn ? was : { ...was, turn, failure }));
      }
    },
    [sb, id],
  );

  useEffect(() => {
    // The state changes only after the answer arrives, not during this effect.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void refresh();
    // The other person may have changed something while this phone was locked.
    const back = () => {
      if (document.visibilityState === "visible") void refresh(true);
    };
    document.addEventListener("visibilitychange", back);
    return () => document.removeEventListener("visibilitychange", back);
  }, [refresh]);

  const store = useMemo<Store | null>(() => {
    if (!loaded) return null;
    const change = async <T,>(write: Promise<T>): Promise<T> => {
      try {
        const result = await write;
        await refresh();
        return result;
      } catch (error) {
        // The change may have arrived although the answer did not, so look before the next try.
        void refresh(true);
        throw error;
      }
    };
    const undoable = async (write: Promise<Undo>) => {
      const undo = await change(write);
      return () => change(undo());
    };
    // A wine taken off the saved list stays in the database, because nobody can delete one.
    const listed = loaded.cellar.filter((bottle) => changes.owned(bottle) || bottle.saved);
    return {
      cellar: listed,
      email,
      lookUp: async (query) => {
        if ("photo" in query) return lookUp(sb, query);
        // Your own wines first: they need no AI and carry your ratings.
        const found = changes.search(query.name, listed);
        if (found.length > 1) throw new db.Shown(`${found.length} of your wines match. Add the producer or the year.`);
        return found[0] ?? lookUp(sb, query);
      },
      buy: (wine) => undoable(db.buy(sb, wine, loaded)),
      save: (wine) => undoable(db.save(sb, wine, loaded)),
      unsave: (wine) => change(db.setDates(sb, wine, { saved_at: null })),
      correct: (id, wine) => change(db.correct(sb, id, wine)),
      rate: (bottle, rating) => change(db.rate(sb, bottle, rating, listed)),
      // Only this phone: the other devices stay signed in.
      signOut: async () => {
        await sb.auth.signOut({ scope: "local" });
      },
    };
  }, [loaded, sb, email, refresh]);

  if (failure) {
    return (
      <Frame>
        <section>
          <h1>Something went wrong</h1>
          <p role="alert">{failure}</p>
          <button type="button" className="main" onClick={() => void refresh()}>
            Try again
          </button>
          <button type="button" onClick={() => void sb.auth.signOut({ scope: "local" })}>
            Sign out
          </button>
        </section>
      </Frame>
    );
  }
  return store ? <Frame store={store}>{children}</Frame> : <Frame><Loading /></Frame>;
}

/** The page around a screen. The menu appears once there is a cellar to show. */
function Frame({ store, children }: { store?: Store; children: ReactNode }) {
  return (
    <Context value={store ?? null}>
      <header>
        Decant
        {store && <Nav waiting={changes.toRate(store.cellar).length} />}
      </header>
      <main>{children}</main>
    </Context>
  );
}

/** The end of each screen: who is signed in, or what the sample is. */
export function Foot({ children }: { children: ReactNode }) {
  const { email, signOut } = useCellar();
  if (email === null) return <aside>{children}</aside>;
  return (
    <aside>
      <p>Signed in as {email}</p>
      <ul>
        <li>
          <button type="button" onClick={() => void signOut()}>
            Sign out
          </button>
        </li>
      </ul>
    </aside>
  );
}

function Loading() {
  return (
    <section aria-busy="true">
      <p role="status" className="unseen">
        Loading your cellar
      </p>
      <Drawing wine={BLANK} />
    </section>
  );
}

function Nav({ waiting }: { waiting: number }) {
  const path = usePathname();
  return (
    <nav aria-label="Main">
      <Link href="/" aria-current={path === "/" ? "page" : undefined}>
        Check
      </Link>
      <Link href="/rate/" aria-current={path.startsWith("/rate") ? "page" : undefined}>
        Rate{waiting > 0 && ` (${waiting})`}
      </Link>
      <Link href="/cellar/" aria-current={path.startsWith("/cellar") ? "page" : undefined}>
        Cellar
      </Link>
    </nav>
  );
}

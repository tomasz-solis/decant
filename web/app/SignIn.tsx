"use client";

import type { SupabaseClient } from "@supabase/supabase-js";
import { useRef, useState, type FormEvent } from "react";
import { Shelf } from "./Drawing.tsx";

/** Email and password for the people who already have an account. Nobody can sign up here. */
export function SignIn({ sb }: { sb: SupabaseClient }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const password = useRef<HTMLInputElement>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    const form = new FormData(event.currentTarget);
    const email = String(form.get("email")).trim();
    const secret = String(form.get("password"));
    if (!email || !secret) {
      setError("Enter your email and password.");
      event.currentTarget.querySelector<HTMLInputElement>(email ? "#password" : "#email")?.focus();
      return;
    }
    setBusy(true);
    setError("");
    // On success the page above notices and swaps this form for the cellar.
    const { error: failed } = await sb.auth
      .signInWithPassword({ email, password: secret })
      .catch(() => ({ error: { status: undefined } }));
    if (!failed) return;
    setBusy(false);
    setError(
      failed.status === 400
        ? "Wrong email or password."
        : failed.status === 429
          ? "Too many tries. Wait a few minutes, then try again."
          : "Couldn't sign in. Check your connection, then try again.",
    );
    password.current?.focus();
  }

  return (
    <section>
      <Shelf />
      <h1>Sign in</h1>
      <form className="sign-in" onSubmit={submit} noValidate>
        <label htmlFor="email">Email</label>
        <input id="email" name="email" type="email" autoComplete="username" inputMode="email" autoCapitalize="none" />
        <label htmlFor="password">Password</label>
        <input
          id="password"
          name="password"
          ref={password}
          type="password"
          autoComplete="current-password"
          aria-describedby={error ? "sign-in-error" : undefined}
        />
        {error && (
          <p id="sign-in-error" className="error" role="alert">
            {error}
          </p>
        )}
        <button type="submit" className="main" aria-disabled={busy}>
          {busy ? "Signing in" : "Sign in"}
        </button>
      </form>
    </section>
  );
}

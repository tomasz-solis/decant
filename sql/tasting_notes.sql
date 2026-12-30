-- Decant - what a wine usually smells and tastes like, and how full it is.
--
-- Run once in the Supabase SQL editor, after personal_ratings.sql and before
-- publishing the app version that shows these. Running it twice is safe, and
-- the old app does not notice it.

BEGIN;

ALTER TABLE public.wines
    ADD COLUMN IF NOT EXISTS smell text CHECK (length(smell) <= 300),
    ADD COLUMN IF NOT EXISTS taste text CHECK (length(taste) <= 300),
    -- The old `body` column holds numbers the first AI guessed, so it is not used.
    ADD COLUMN IF NOT EXISTS body_style text CHECK (body_style IN ('Light', 'Medium', 'Full'));

GRANT INSERT (smell, taste, body_style), UPDATE (smell, taste, body_style)
    ON public.wines TO authenticated;

COMMIT;

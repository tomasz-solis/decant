-- Decant - let the previous app version work again after personal_ratings.sql.
--
-- Only needed if you have to put the old app back. It deletes nothing: new
-- ratings stay in `tastings`, and `wines` still holds the old ones. Access
-- stays limited to cellar members, so guests still see nothing.

BEGIN;
GRANT SELECT, INSERT, UPDATE ON public.wines TO authenticated;
-- The old app saves 0 for "no vintage" and offers values the new limits refuse.
ALTER TABLE public.wines
    DROP CONSTRAINT wines_vintage_range,
    DROP CONSTRAINT wines_color_known,
    DROP CONSTRAINT wines_sweetness_known;
COMMIT;

-- Decant - export the wines, to be rated again. Read-only: it changes nothing.
--
-- Run in the Supabase SQL editor and download the result as CSV. The old scores
-- are left out on purpose, so they cannot influence the new ones.
--
-- Fill in the last four columns, each from your own memory. Leave a cell empty
-- when you did not try the wine or do not remember it.
--   score   1 to 10
--   liked   yes or no
--
-- It returns no accounts, emails or notes.

SELECT
    w.id,
    w.wine_name,
    w.producer,
    nullif(w.vintage, 0) AS vintage,
    w.wine_color,
    w.region,
    w.country,
    -- This column does not exist before sql/personal_ratings.sql has run.
    to_jsonb(w) ->> 'grape' AS grape,
    w.is_sparkling,
    w.is_natural,
    w.sweetness,
    w.price,
    w.created_at::date AS added_on,
    '' AS my_score,
    '' AS my_liked,
    '' AS partner_score,
    '' AS partner_liked
FROM public.wines w
ORDER BY w.wine_color, w.wine_name, w.id;

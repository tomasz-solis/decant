-- Decant - export the old ratings, notes and AI flavour numbers. Read-only: it
-- changes nothing.
--
-- Run after both of you have filled in the file from export_wines.sql, and
-- download the result as CSV. `rated_by` is A or B, never an account id. The
-- notes are your own text, so keep the file out of git.

SELECT
    w.id,
    CASE dense_rank() OVER (ORDER BY w.user_id) WHEN 1 THEN 'A' WHEN 2 THEN 'B' ELSE 'other' END AS rated_by,
    w.score AS old_score,
    w.liked AS old_liked,
    w.acidity,
    w.minerality,
    w.fruitiness,
    w.tannin,
    w.body,
    w.notes
FROM public.wines w
ORDER BY w.id;

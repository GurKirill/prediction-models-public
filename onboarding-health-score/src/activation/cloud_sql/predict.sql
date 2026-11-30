SELECT org_id, cutoff_ts, label, probabilities, raw_score
FROM ML.PREDICT(
  MODEL `{model_id}`,
  (
    SELECT org_id, cutoff_ts,
{input_projection}
    FROM `{input_table_id}`
  )
)

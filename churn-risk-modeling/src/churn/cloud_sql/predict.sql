SELECT org_id, cutoff_ts, label, probabilities, raw_score
FROM ML.PREDICT(
  MODEL `{model_id}`,
  (
    SELECT org_id, cutoff_ts,
      {inputs}
    FROM `{input_table}`
  )
)
ORDER BY org_id, cutoff_ts

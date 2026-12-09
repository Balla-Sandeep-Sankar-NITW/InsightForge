// The guided journey: step definitions, per-step status and the single "what next?" suggestion.
// All of it is derived from agent statuses and a few counts, so the UI can never disagree with the backend.

export const STEPS = [
  { key: 'data', label: 'Data', blurb: 'Look at the table you uploaded.' },
  { key: 'understand', label: 'Understand', blurb: 'See what is in your data and what is wrong with it.' },
  { key: 'clean', label: 'Clean', blurb: 'Approve the fixes the Cleaning Agent proposes.' },
  { key: 'explore', label: 'Explore', blurb: 'Charts, key findings, and questions in plain English.' },
  { key: 'analyze', label: 'Analyze', blurb: 'Statistics, PCA / t-SNE / UMAP, feature selection, time series and anomalies. Optional.' },
  { key: 'build', label: 'Build', blurb: 'Train models. Quick start takes one click.' },
  { key: 'results', label: 'Results', blurb: 'Compare models, see why, and try predictions.' },
  { key: 'share', label: 'Share', blurb: 'Insights and a PDF report.' },
]

const st = (agents, name) => agents.find((a) => a.agent === name)?.status || 'not_started'

export function stepStatuses({ agents, models, reports, visited }) {
  const prof = st(agents, 'profiling'), clean = st(agents, 'cleaning'), eda = st(agents, 'eda'), viz = st(agents, 'visualization')
  const ml = st(agents, 'ml_training'), ev = st(agents, 'evaluation'), ins = st(agents, 'insights')
  const busy = (...s) => s.some((x) => x === 'running')
  const out = {}
  out.data = 'done'
  out.understand = prof === 'completed' ? 'done' : busy(prof) ? 'busy' : 'todo'
  out.clean = clean === 'awaiting_approval' ? 'action' : clean === 'completed' ? 'done' : busy(clean) ? 'busy' : 'todo'
  out.explore = busy(eda, viz) ? 'busy' : (eda === 'completed' && viz === 'completed' && visited.explore) ? 'done' : 'todo'
  out.analyze = visited.analyze ? 'done' : 'todo'
  out.build = busy(ml) ? 'busy' : models > 0 ? 'done' : 'todo'
  out.results = busy(ev, ins) ? 'busy' : (models > 0 && ev === 'completed') ? (visited.results ? 'done' : 'action') : 'todo'
  out.share = reports > 0 ? 'done' : 'todo'
  return out
}

export function nextAction({ id, agents, models, reports, visited }) {
  const base = `/d/${id}`
  const s = (n) => st(agents, n)
  if (s('profiling') === 'running' || s('profiling') === 'waiting') return { label: 'Profiling your data', busy: true, to: `${base}/understand`, why: 'The Profiling Agent is checking every column.' }
  if (s('cleaning') === 'awaiting_approval') return { label: 'Review cleaning plan', to: `${base}/clean`, why: 'The Cleaning Agent has proposed fixes. Nothing changes until you approve.', urgent: true }
  if (s('cleaning') === 'running' || s('eda') === 'running' || s('visualization') === 'running') return { label: 'Agents are working', busy: true, to: `${base}/explore`, why: 'Cleaning and exploration are in progress.' }
  if (s('ml_training') === 'running') return { label: 'Training in progress', busy: true, to: `${base}/build`, why: 'Models are training in the background.' }
  if (s('cleaning') === 'not_started') return { label: 'See what is in your data', to: `${base}/understand`, why: 'Start with the profile.' }
  if (!visited.explore) return { label: 'Explore your data', to: `${base}/explore`, why: 'Charts and key findings are ready. Optional, but it helps you choose what to predict.' }
  if (!visited.analyze && models === 0) return { label: 'Analyze in depth', to: `${base}/analyze`, why: 'Optional. Test hypotheses, reduce dimensions, rank features, forecast, or find anomalies. You can skip straight to Build.' }
  if (models === 0) return { label: 'Build your first model', to: `${base}/build`, why: 'Quick start trains and compares several models in one click.' }
  if (!visited.results) return { label: 'See how your model did', to: `${base}/results`, why: 'Models are trained and compared. See the best one, why it predicts what it does, and try it.' }
  if (reports === 0) return { label: 'Create your report', to: `${base}/share`, why: 'Turn everything into a PDF you can share.' }
  return { label: 'Download your report', to: `${base}/share`, why: 'You have completed every step. Keep experimenting any time.', done: true }
}

export const METRIC_HELP = {
  accuracy: 'Share of all predictions that were correct.',
  balanced_accuracy: 'Accuracy averaged over classes, so rare classes count equally.',
  precision: 'When the model says "yes", how often is it right?',
  recall: 'Of all real "yes" cases, how many did the model find?',
  f1: 'One number that balances precision and recall (higher is better).',
  f1_macro: 'F1 averaged over classes without weighting by size.',
  roc_auc: 'How well the model ranks positives above negatives (0.5 is chance, 1 is perfect).',
  log_loss: 'Penalises confident wrong answers (lower is better).',
  mcc: 'Correlation between predictions and truth (−1 to 1).',
  r2: 'Share of the variation in the target the model explains (1 is perfect).',
  mae: 'Average size of the error, in the target’s own units.',
  mse: 'Average squared error (punishes big misses).',
  rmse: 'Typical error size, in the target’s own units.',
  median_ae: 'The middle error. Less affected by outliers than MAE.',
  explained_variance: 'Like R², ignoring constant bias.',
  mape: 'Average error as a percentage of the true value.',
  silhouette: 'How well separated the groups are (−1 to 1, higher is better).',
  davies_bouldin: 'How much groups overlap (lower is better).',
  calinski_harabasz: 'Ratio of between-group to within-group spread (higher is better).',
  n_clusters: 'Number of groups found.',
  noise_pct: 'Share of rows that fit no group.',
}
export const METRIC_NAME = { accuracy: 'Accuracy', balanced_accuracy: 'Balanced accuracy', precision: 'Precision', recall: 'Recall', f1: 'F1 score', f1_macro: 'F1 (macro)', roc_auc: 'ROC-AUC', log_loss: 'Log loss', mcc: 'MCC', r2: 'R²', mae: 'MAE', mse: 'MSE', rmse: 'RMSE', median_ae: 'Median error', explained_variance: 'Explained variance', mape: 'MAPE %', silhouette: 'Silhouette', davies_bouldin: 'Davies-Bouldin', calinski_harabasz: 'Calinski-Harabasz', n_clusters: 'Groups found', noise_pct: 'Noise %' }

// Headline in plain language for a model row/record.
export function verdict(model, target) {
  const t = model.test || model.metrics?.test || {}
  const task = model.task
  const pct = (v) => `${Math.round(v * 100)}%`
  if (task === 'classification') return `Gets about ${pct(t.accuracy ?? 0)} of cases right on data it has never seen${target ? ` when predicting ${target}` : ''}.`
  if (task === 'regression') return `Explains about ${pct(Math.max(0, t.r2 ?? 0))} of the variation in ${target || 'the target'}; a typical miss is ${Number((t.mae ?? 0).toPrecision(3))}.`
  return `Found ${t.n_clusters ?? '?'} groups${t.silhouette !== undefined ? ` (separation score ${t.silhouette.toFixed(2)})` : ''}.`
}

export const FIT = {
  good: { kind: 'ok', label: 'Healthy fit', text: 'Scores on training and unseen data are close. The model should hold up on new data.' },
  mild_overfitting: { kind: 'warn', label: 'Slightly over-fitted', text: 'It does a bit better on training data than on new data. Usually acceptable.' },
  overfitting: { kind: 'bad', label: 'Over-fitted', text: 'It memorised the training data and does much worse on new data. Try a simpler model or more data.' },
  underfitting: { kind: 'bad', label: 'Under-fitted', text: 'It is too simple to find the pattern. Try a more flexible model or better features.' },
  unstable: { kind: 'warn', label: 'Unstable', text: 'Scores swing between folds, so results may not be reliable. More data would help.' },
  weak: { kind: 'warn', label: 'Weak groups', text: 'The groups overlap a lot, so the data may not have clear natural groups.' },
}

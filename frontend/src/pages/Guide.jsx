import { Link } from 'react-router-dom'
import DocLayout from '../components/DocLayout'
import { STEPS } from '../lib/guide'

const TOC = [['what', 'What it is'], ['start', 'Quick start'], ['steps', 'The eight steps'], ['versions', 'Versions'], ['help', 'Agents and questions'], ['keys', 'Search and shortcuts'], ['account', 'Account and sign-in'], ['tips', 'Getting better results'], ['glossary', 'Glossary']]

// What each step shows and what the person does there. The one-line summaries come from lib/guide.js so the two never drift apart.
const DETAIL = {
  data: ['See the table exactly as uploaded, page by page, and download the current version as CSV.', 'Every change you make is stored as a new version here. Tick two versions to see what differs, and delete versions you no longer need (the original upload cannot be deleted).'],
  understand: ['A plain-language profile: how much is missing, duplicated or odd, and which columns look like IDs or dates stored as text.', 'The Cleaning Agent has not changed anything yet. You can rename columns, change their type or replace values from the column list, and pick a column to predict.'],
  clean: ['The Cleaning Agent proposes fixes, each with a reason. You approve or skip them one by one.', 'Approved fixes create a new version, so the original is safe. From here you can also create new columns or edit, combine and reshape the table (filter, sort, sample, group, summarise, join another dataset).'],
  explore: ['Key findings, ready-made charts, and a box to ask for anything in plain English, such as “average price by city”.', 'Open “Build a chart yourself” at the bottom to choose the chart type and columns. The new chart is added at the top and the page scrolls to it. Use Expand on any chart to see it large.'],
  analyze: ['Optional tools for going deeper: statistical tests, PCA / t-SNE / UMAP, feature selection, time series and anomaly detection.', 'Each tool explains its result in words first, then shows the numbers and charts behind it.'],
  build: ['Tell the agents what you want: predict a category, predict a number, or find natural groups. Choose the column to predict, which columns to use, and a method (or let the agents decide).', 'Quick start trains with recommended settings in one click. Models are always scored on rows they did not train on.'],
  results: ['Compare every model that was trained, then open one to see why it behaves as it does, run checks, and try it on new rows or a new file.', 'The best model is marked. Models can be deleted and retrained from the same screen.'],
  share: ['Plain-language insights, and a PDF report you can download.', 'The report covers the data, the cleaning, the findings and the best model, and ends with the settings used and a glossary.'],
}

export default function Guide() {
  return (
    <DocLayout title="Guide" stamp="How InsightForge works, in about five minutes" toc={TOC}>
      <p className="lede">You bring a table. The agents do the repetitive work, such as profiling, cleaning proposals, charts and model training, so your time goes into <strong>reading the data and deciding what it means</strong>, not into writing code.</p>

      <h2 id="what">What it is</h2>
      <p>InsightForge turns a CSV or Excel file into an analysis in eight steps: look at the data, understand it, clean it, explore it, go deeper if you want, build models, read the results, and share a report. It works on your data only, and <strong>nothing is changed until you approve it</strong>. Your original upload is never overwritten.</p>

      <h2 id="start">Quick start</h2>
      <ol>
        <li><strong>Add data.</strong> On the Datasets page, drop in a CSV, TSV or Excel file, or pick one of the samples to try the whole workflow first.</li>
        <li><strong>Follow the highlighted step.</strong> The strip across the top shows the eight steps. A dot on a step means it needs you. On the dataset&rsquo;s overview page, the large panel always says what to do next.</li>
        <li><strong>Approve what the agents propose.</strong> You will be asked before any change is made to your data.</li>
      </ol>
      <div className="callout">In a hurry? Upload a file, open <strong>Clean</strong> and approve the plan, then open <strong>Build</strong>, choose the column you want to predict, and press <strong>Quick start</strong>.</div>

      <h2 id="steps">The eight steps</h2>
      {STEPS.map((s, i) => (
        <div key={s.key} className="stepdoc">
          <span className="no">{String(i + 1).padStart(2, '0')}</span>
          <div><h3>{s.label}</h3><p><strong>{s.blurb}</strong></p>{DETAIL[s.key].map((t) => <p key={t}>{t}</p>)}</div>
        </div>))}

      <h2 id="versions">Versions</h2>
      <p>Every change to the data, whether cleaning, new columns or reshaping, is saved as a new version (v1, v2, v3 and so on). Use the version box in the top bar to choose which version every page shows. Versions can be compared and deleted from the Data step. A version cannot be deleted while trained models depend on it, and the original upload is always kept.</p>

      <h2 id="help">Agents and questions</h2>
      <ul>
        <li><strong>Ask the agents</strong> (button at the bottom right) answers questions about your data, draws charts on request, and explains models.</li>
        <li>The <strong>agents indicator</strong> in the top bar shows who is working. Open it for the full log of what was decided and why.</li>
        <li><strong>Experiment history</strong> lists every model you have trained so you can look back and compare.</li>
      </ul>

      <h2 id="keys">Search and shortcuts</h2>
      <p>Press <kbd>Ctrl</kbd> <kbd>K</kbd> (<kbd>⌘</kbd> <kbd>K</kbd> on a Mac), or <kbd>/</kbd>, to open search. It finds steps, tools, datasets, versions and actions, and shows what each one does before you open it. <kbd>Tab</kbd> switches between everything, places to go and actions.</p>
      <ul>
        <li><kbd>[</kbd> and <kbd>]</kbd> move to the previous or next step.</li>
        <li><kbd>?</kbd> shows the shortcut list, and <kbd>Esc</kbd> closes whatever is open.</li>
        <li>The moon / sun button in the top bar switches between light and dark.</li>
      </ul>

      <h2 id="account">Account and sign-in</h2>
      <p>Create an account with your email and a password. We email you a 6-digit code once, to confirm the address is yours. After that, signing in with your password sends no email. If you forget the password, choose <strong>Forgot password</strong> and we send another one-time code. If the server allows it, you can also sign in with an emailed code. Set or change your password on the <Link to="/account">Account</Link> page. The use of your data is described in the <Link to="/terms">Terms and conditions</Link>.</p>

      <h2 id="tips">Getting better results</h2>
      <ul>
        <li>Start with the <strong>Understand</strong> step and read what needs attention before you build anything.</li>
        <li>Remove columns that give the answer away. An ID, or a column recorded after the outcome, can make a model look brilliant and fail on new data.</li>
        <li>Prefer one clear question: one column to predict, chosen by you.</li>
        <li>Judge models by the score on data they did not see, and check the diagnosis notes for over-fitting.</li>
        <li>Treat results as evidence, not proof, and check them against what you know about the subject.</li>
      </ul>

      <h2 id="glossary">Glossary</h2>
      <dl className="gloss">
        <dt>Target</dt><dd>The column you want to predict, such as “churned” or “price”.</dd>
        <dt>Feature</dt><dd>A column the model is allowed to use to make its prediction.</dd>
        <dt>Classification, regression, clustering</dt><dd>Predicting a category (will this customer leave?), predicting a number (what will it cost?), and finding groups of similar rows without a target.</dd>
        <dt>Hold-out (test) data</dt><dd>Rows kept aside during training and used only to score the model, so the score reflects how it will do on new data.</dd>
        <dt>Cross-validation</dt><dd>Training and scoring several times on different splits of the data, to see how stable a result is.</dd>
        <dt>Over-fitting</dt><dd>When a model memorises the training rows instead of learning the pattern, so it scores well on them and badly on new rows.</dd>
        <dt>Version</dt><dd>One saved state of your table. Every change makes a new one and the original is kept.</dd>
        <dt>Anomaly</dt><dd>A row that does not look like the rest. It may be an error, or the most interesting row in the table.</dd>
      </dl>
    </DocLayout>
  )
}

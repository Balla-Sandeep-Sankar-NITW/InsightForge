import DocLayout from '../components/DocLayout'

// Terms for using InsightForge. The operator of a deployment should review this text (ideally with a lawyer) and adapt it to their own situation.
const TOC = [['using', 'Using the service'], ['account', 'Your account'], ['data', 'Your data'], ['ai', 'AI-assisted features'], ['results', 'Results are not advice'], ['use', 'Acceptable use'], ['availability', 'Availability'], ['liability', 'Liability'], ['changes', 'Changes and contact']]

export default function Terms() {
  return (
    <DocLayout title="Terms and conditions" stamp="Last updated December 2026" toc={TOC}>
      <p className="lede">InsightForge helps you explore, clean and model your own data. These terms explain the rules for using it and what happens to what you upload. Please read them before you create an account.</p>

      <h2 id="using">1. Using the service</h2>
      <p>By creating an account or using InsightForge you agree to these terms. If you do not agree, please do not use the service. You must be old enough to enter a binding agreement where you live, and if you use InsightForge for an organisation you confirm that you may accept these terms on its behalf.</p>

      <h2 id="account">2. Your account</h2>
      <ul>
        <li>Sign up with your email address and a password you choose, and confirm the address with a one-time code we email to you. Keep the password private and use one that you do not use elsewhere.</li>
        <li>You are responsible for what happens under your account. Tell the operator of this service if you think someone else has gained access.</li>
        <li>Passwords are stored only as salted one-way hashes, so nobody running the service can read them. If you forget yours, you can reset it with a code sent to your email address.</li>
        <li>You can delete your account at any time from the Account page. That also deletes everything in it.</li>
      </ul>

      <h2 id="data">3. Your data</h2>
      <p><strong>You keep ownership of everything you upload</strong> and of what you create from it. You give the service permission to store and process it for one purpose: to run the analyses you ask for and show you the results.</p>
      <ul>
        <li><strong>You need the right to use it.</strong> Only upload data you are allowed to use and to process this way. Take particular care with personal, confidential or regulated information, and remove what you do not need before uploading.</li>
        <li><strong>It is private to your account.</strong> Other users cannot see your datasets, models or reports. The people who run the service can technically access the storage it runs on, and will do so only to keep the service working or where the law requires.</li>
        <li><strong>The original is kept as you uploaded it.</strong> Cleaning and other changes are saved as new versions. You can delete versions you no longer need, and you can delete whole datasets.</li>
        <li><strong>Deleting means deleting.</strong> Deleting a dataset or your account removes its versions, models, reports and analysis from the service. Copies in routine backups, if any exist, are removed as those backups expire.</li>
      </ul>

      <h2 id="ai">4. AI-assisted features</h2>
      <p>Some explanations and answers (for example in the Ask panel) can be written with the help of a language model, if the operator has connected one. When that happens, <strong>summaries of your data</strong>, such as the dataset name, column names, statistics, findings and model results, and <strong>what you type into the Ask box</strong>, are sent to the provider of that model so it can reply. Your whole table is not sent.</p>
      <p>If you cannot share even summaries like these with a third-party provider, do not upload that data, or ask the operator whether a language model is switched on. Without one, the service falls back to built-in, rule-based explanations.</p>

      <h2 id="results">5. Results are not advice</h2>
      <p>Statistics and models describe patterns in the data you provide. They can be wrong, for example when the data is incomplete, biased or too small, and a model that scores well on past data may do badly on new data. Always check results before relying on them, and do not use them as the only basis for decisions about people&rsquo;s health, legal position, employment, credit or safety. Nothing in InsightForge is professional medical, legal or financial advice.</p>

      <h2 id="use">6. Acceptable use</h2>
      <p>You agree not to:</p>
      <ul>
        <li>use the service for anything unlawful, or to process data you have no right to use;</li>
        <li>try to access another person&rsquo;s account or data, or to get around the service&rsquo;s security or limits;</li>
        <li>upload malware, or files designed to harm or overload the service;</li>
        <li>use automated means to create accounts or to put an unreasonable load on the service.</li>
      </ul>
      <p>The operator may suspend or remove an account that breaks these rules.</p>

      <h2 id="availability">7. Availability</h2>
      <p>InsightForge is provided on a best-effort basis. It may be slow, may pause when idle (a first request can take up to a minute to wake it), and may change or be withdrawn. Download anything you cannot afford to lose, such as cleaned data and reports, and keep your own copy of your original files.</p>

      <h2 id="liability">8. Liability</h2>
      <p>The service is provided &ldquo;as is&rdquo;, without promises that it will be error-free or that results will be accurate or fit for a particular purpose. To the extent the law allows, the operator is not liable for indirect or consequential losses, lost profits, or lost data arising from your use of the service. Nothing in these terms limits liability that cannot legally be limited.</p>

      <h2 id="changes">9. Changes and contact</h2>
      <p>These terms may be updated from time to time. The date at the top shows when they last changed, and continuing to use the service after a change means you accept the new version. Questions about these terms or about your data should go to the person or organisation that runs this deployment of InsightForge.</p>
    </DocLayout>
  )
}

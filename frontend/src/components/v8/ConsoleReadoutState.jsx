import ConsoleHelp from './ConsoleHelp.jsx';

export default function ConsoleReadoutState({loading, error, reason, title}) {
  if (error) return <p className="ow-console-error" role="alert">{error}</p>;
  if (loading) return <p className="ow-console-note" role="status">{loading}</p>;
  return <div className="ow-console-state">
    {title&&<h4 className="ow-console-heading">{title}<ConsoleHelp label={`${title}缺测原因`}>{reason}</ConsoleHelp></h4>}
    <p role="status">无</p>
    {!title&&<ConsoleHelp label="缺测原因">{reason}</ConsoleHelp>}
  </div>;
}

import React, { useEffect, useRef, useState } from 'react';
import { api } from './api';
import Icon from './Icon';

function Prediction({ result }) {
  const imageDialog = useRef(null);
  return <article className="result-card">
    <div className="result-heading">
      <h3 className="filename">{result.filename}</h3>
      <span className="tag">{result.mode_label}</span>
    </div>
    <button className="annotated-link" onClick={() => imageDialog.current.showModal()} aria-label="Agrandir l’image annotée">
      <img className="annotated-image" src={result.annotated_image} alt={`Image complète analysée : ${result.summary}`} />
      <span className="zoom-label" aria-hidden="true">Agrandir <span>＋</span></span>
    </button>
    <dialog ref={imageDialog} className="image-dialog" aria-label="Image annotée agrandie" onClick={e => { if (e.target === imageDialog.current) imageDialog.current.close(); }}>
      <div className="dialog-heading"><strong>Image annotée</strong><button onClick={() => imageDialog.current.close()}>Fermer</button></div>
      <p className="small">Faites défiler l’image pour lire les cadres à leur taille réelle.</p>
      <div className="dialog-image-scroll"><img src={result.annotated_image} alt="Photo complète avec les objets encadrés et leurs scores" /></div>
    </dialog>
    <div className="visual-summary">
      <p className="generated-summary">{result.summary}</p>
      {result.results.length > 1 && <ol className="object-list">{result.results.map((object, i) =>
        <li key={i}><span>{i + 1}</span>{object.display_label ?? object.class_label ?? 'Pas d’obstacle reconnu'}</li>
      )}</ol>}
    </div>
    <div className="visual-result-footer">
      <span>{result.note}</span>
      <a href={result.annotated_image} download={`road-ai-${result.filename}.jpg`}>Télécharger l’image</a>
    </div>
  </article>;
}

function Responses({turn}) {
  return turn.responses.map((reply,i) => reply.error
    ? <p role="alert" className="error" key={i}>{reply.error}</p>
    : <Prediction key={i} result={reply.result}/>);
}

function PreviousTurn({turn}) {
  const [open, setOpen] = useState(false);
  return <details className="past-turn" onToggle={event=>setOpen(event.currentTarget.open)}>
    <summary><Icon name="photo"/><span>{turn.title}</span><small>{turn.mode==='focus'?'Focus':'Vision'}</small></summary>
    {open && <Responses turn={turn}/>}
  </details>;
}

export default function Analysis({ examples, health, labels }) {
  const [mode, setMode] = useState('vision');
  const [files, setFiles] = useState([]), [previews, setPreviews] = useState([]);
  const [turns, setTurns] = useState([]), [error, setError] = useState('');
  const [busy, setBusy] = useState(false), [dragging, setDragging] = useState(false);
  const [showExamples, setShowExamples] = useState(false);
  const [selectedClass, setSelectedClass] = useState('traffic_light'), [page, setPage] = useState(0);
  const inputRef = useRef(null), dragDepth = useRef(0), answerRef = useRef(null), controller = useRef(null);
  const submitted = useRef(false);
  useEffect(() => {
    const urls = files.map(file => URL.createObjectURL(file));
    setPreviews(urls);
    return () => urls.forEach(URL.revokeObjectURL);
  }, [files]);
  useEffect(() => () => controller.current?.abort(), []);
  const active = turns.at(-1);
  useEffect(() => {
    if (active?.id) answerRef.current?.scrollIntoView({block:'start', behavior:'instant'});
  }, [active?.id]);

  function chooseFiles(list) {
    if (busy) return;
    const incoming = Array.from(list);
    if (!incoming.length) return;
    if (incoming.some(file => !['image/png', 'image/jpeg', 'image/webp'].includes(file.type))) {
      setError('Choisir uniquement des images PNG, JPEG ou WebP.'); return;
    }
    const previous = submitted.current ? [] : files;
    const chosen = [...previous, ...incoming].filter((file, i, all) =>
      all.findIndex(other => other.name === file.name && other.size === file.size && other.lastModified === file.lastModified) === i
    );
    if (chosen.length > 8) { setError('Choisir au maximum 8 images.'); return; }
    if (chosen.some(file => file.size > 8 * 1024 * 1024)) { setError('Chaque image doit faire moins de 8 Mo.'); return; }
    submitted.current = false;
    setError(''); setFiles(chosen);
  }

  async function run(example = null) {
    if (controller.current || (!example && !files.length)) return;
    const items = example ? [example] : files;
    const request = new AbortController();
    const id = turns.length ? turns.at(-1).id + 1 : 1;
    controller.current = request;
    submitted.current = true;
    if (example) setFiles([]);
    setBusy(true); setError(''); setShowExamples(false);
    const title = items.map(item => item.name || item.filename).join(', ');
    const turn = { id, title, mode, total: items.length, responses: [] };
    setTurns(previous => [...previous.slice(-7), turn]);
    try {
      for (const item of items) {
        let response;
        try {
          const options = { method:'POST', signal:request.signal };
          let url = `/api/analyze?mode=${mode}`;
          if (example) {
            url = `/api/examples/${example.id}/analyze?mode=${mode}`;
          } else {
            options.body = new FormData();
            options.body.append('files',item);
          }
          const data = await api(url,options);
          response = { result:data.results[0] };
        } catch (e) {
          if (request.signal.aborted) break;
          response = { error:`${item.name || item.filename} — ${e.message}` };
        }
        if (request.signal.aborted) break;
        setTurns(previous => previous.map(t => t.id===id ? {...t,responses:[...t.responses,response]} : t));
      }
    } finally {
      controller.current = null;
      if (!request.signal.aborted) setBusy(false);
    }
  }

  const matching = examples.filter(example => example.class_name === selectedClass);
  const shown = matching.slice(page * 6, page * 6 + 6);


  return <div className={`analysis-workspace ${dragging ? 'is-dragging' : ''}`}
    onDragEnter={e => {
      if (Array.from(e.dataTransfer.types).includes('Files')) {
        e.preventDefault(); dragDepth.current++; if (!busy) setDragging(true);
      }
    }}
    onDragOver={e => { e.preventDefault(); e.dataTransfer.dropEffect = busy ? 'none' : 'copy'; }}
    onDragLeave={e => { e.preventDefault(); dragDepth.current = Math.max(0, dragDepth.current - 1); if (!dragDepth.current) setDragging(false); }}
    onDrop={e => { e.preventDefault(); dragDepth.current = 0; setDragging(false); chooseFiles(e.dataTransfer.files); }}>
    {dragging && <div className="drag-overlay"><Icon name="upload" /><h2>Déposez vos images ici</h2><p>Jusqu’à 8 images par analyse.</p></div>}

    <div className="thread">
      {!active && <section className="welcome">
        <div className="contours" aria-hidden="true"/>
        <span className="welcome-mark"><Icon name="scan"/></span>
        <h1>Quelle scène<br/><em>analysons-nous ?</em></h1>
        <p>Ajoutez une photo pour repérer les objets routiers.</p>
      </section>}
      {turns.slice(0,-1).map(turn => <PreviousTurn key={turn.id} turn={turn}/>)}
      {active && <section className="turn" ref={answerRef} aria-label="Dernière analyse">
        <p className="user-message"><Icon name="photo"/><span>{active.title}</span></p>
        <h2 className="answer-name"><span className="mini-mark"><Icon name="scan"/></span>Road ai <small>{active.mode==='focus'?'Focus':'Vision'}</small></h2>
        <Responses turn={active}/>
        {busy && <div className="progress" role="status"><span className="spinner"/>Analyse de l’image {Math.min(active.responses.length+1,active.total)} sur {active.total}…</div>}
      </section>}
    </div>

    <div className="composer">
      <fieldset className="mode-picker" disabled={busy}>
        <legend>Mode d’analyse</legend>
        {[
          ['vision','Vision','Plusieurs objets','layers'],
          ['focus','Focus','Un objet principal','scan']
        ].map(([value,name,description,icon]) => <label className="mode-choice" key={value}>
          <input type="radio" name="mode" checked={mode===value} onChange={()=>setMode(value)} aria-label={name+' · '+(value==='focus'?'un objet':'plusieurs objets')}/>
          <Icon name={icon}/><span><strong>{name}</strong><small>{description}</small></span>
        </label>)}
      </fieldset>
      <div className="composer-box">
        <input ref={inputRef} className="file-input" aria-label="Choisir les images à analyser" disabled={busy} type="file" accept="image/png,image/jpeg,image/webp" multiple onChange={e=>{chooseFiles(e.target.files);e.target.value='';}}/>
        {files.length>0 ? <div className="previews" aria-label="Images sélectionnées">{files.map((file,i)=><figure key={file.name+file.lastModified+file.size}>
          <img src={previews[i]} alt={file.name}/><figcaption>{file.name}</figcaption>
          <button className="remove-file" disabled={busy} aria-label={`Retirer ${file.name}`} onClick={()=>{setFiles(files.filter((_,j)=>j!==i));setError('');}}>×</button>
        </figure>)}</div> : <button className="empty-preview" disabled={busy} onClick={()=>inputRef.current?.click()}>
          <Icon name="upload"/><span><strong>Déposez vos photos</strong><small>ou cliquez pour les choisir</small></span>
        </button>}
        <div className="composer-actions">
          <button className="attach" disabled={busy} onClick={()=>inputRef.current?.click()}><Icon name="plus"/>Importer</button>
          <button className="examples-toggle" aria-expanded={showExamples} aria-label="Essayer une image du jeu de test" onClick={()=>setShowExamples(!showExamples)}><Icon name="photo"/>Exemples</button>
          <button className="send" aria-label="Analyser" disabled={busy||!health||!files.length} onClick={()=>run()}><Icon name="scan"/><span>Analyser</span></button>
        </div>
      </div>
      {error && <div className="error" role="alert">{error}</div>}
      <p className="file-limits">PNG, JPEG ou WebP · 8 images maximum · 8 Mo par image</p>
    </div>
    {showExamples && <section className="panel examples">
      <div className="panel-heading"><div><h2>Images du jeu de test</h2><p className="muted">Choisissez un exemple pour lancer l’analyse.</p></div><label>Classe réelle<select value={selectedClass} disabled={busy} onChange={e => { setSelectedClass(e.target.value); setPage(0); }}>{Object.keys(labels).filter(c => c !== 'obstacle').map(c => <option value={c} key={c}>{labels[c]}</option>)}</select></label></div>
      <div className="sample-grid">{shown.map(example => <button className="sample" disabled={busy || !health} key={example.id} onClick={() => run(example)}><img src={example.url} alt={`Exemple réel : ${example.label}`}/><span>{example.label}</span><small>Analyser cet exemple</small></button>)}</div>
      <div className="pagination"><span>{matching.length} images · page {page + 1} / {Math.max(1, Math.ceil(matching.length / 6))}</span><button disabled={busy || page === 0} onClick={() => setPage(page - 1)}>Précédent</button><button disabled={busy || (page + 1) * 6 >= matching.length} onClick={() => setPage(page + 1)}>Suivant</button></div>
    </section>}

  </div>;
}

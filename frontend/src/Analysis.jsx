import React, { useEffect, useRef, useState } from 'react';
import { api } from './api';

function Examples({examples, labels, onSelect}) {
  const [category, setCategory] = useState('traffic_light');
  const [page, setPage] = useState(0);
  const matches = examples.filter(item => item.class_name === category);
  const pages = Math.max(1, Math.ceil(matches.length / 6));
  return <section className="panel examples">
    <div className="panel-heading"><h2>Images du jeu de test</h2>
      <label>Classe réelle<select value={category} onChange={e => {setCategory(e.target.value); setPage(0);}}>
        {Object.keys(labels).filter(key => key !== 'obstacle').map(key => <option key={key} value={key}>{labels[key]}</option>)}
      </select></label></div>
    <div className="sample-grid">{matches.slice(page*6, page*6+6).map(item =>
      <button className="sample" key={item.id} onClick={() => onSelect(item)}>
        <img src={item.url} alt=""/><span>{item.filename}</span>
      </button>)}</div>
    <div className="pagination"><span>Page {page+1} sur {pages}</span>
      <button disabled={!page} onClick={() => setPage(page-1)}>Précédent</button>
      <button disabled={page+1 >= pages} onClick={() => setPage(page+1)}>Suivant</button></div>
  </section>;
}

function Photo({item, result, problem, retry}) {
  const [original, setOriginal] = useState(false);
  const dialog = useRef(null);
  const annotated = !!result && !original;
  const src = annotated ? result.annotated_image : item.url;
  const alt = annotated ? result.summary : item.name;
  return <figure className="photo">
    <div className="photo-tools"><strong>{item.name}</strong>
      {result && <button aria-pressed={original} onClick={() => setOriginal(!original)}>Voir l’original</button>}
    </div>
    <button className="canvas" onClick={() => dialog.current.showModal()} aria-label="Agrandir la photo">
      <img src={src} alt={alt}/></button>
    <dialog ref={dialog} className="image-dialog" aria-label="Photo agrandie">
      <div className="dialog-heading"><strong>{item.name}</strong><button onClick={() => dialog.current.close()}>Fermer</button></div>
      <div className="dialog-image-scroll"><img src={src} alt={alt}/></div>
    </dialog>
    <figcaption aria-live="polite">{problem
      ? <div className="error" role="alert">{problem} <button onClick={retry}>Réessayer</button></div>
      : result ? <><p className="generated-summary">{result.summary}</p><a href={result.annotated_image} download={'road-ai-'+item.name+'.jpg'}>Télécharger l’image annotée</a></>
      : <p role="status">Analyse de la photo en cours…</p>}</figcaption>
  </figure>;
}

export default function Analysis({examples, labels, health, visible}) {
  const [items, setItems] = useState([]), [index, setIndex] = useState(0);
  const [mode, setMode] = useState('vision'), [results, setResults] = useState({});
  const [showExamples, setShowExamples] = useState(false), [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');
  const input = useRef(null);
  const item = items[index], key = index + '-' + mode, response = results[key];

  useEffect(() => () => items.forEach(photo => {if (photo.file) URL.revokeObjectURL(photo.url);}), [items]);
  useEffect(() => {
    if (!item || !health || response) return;
    const request = new AbortController();
    const options = {method:'POST', signal:request.signal};
    let url = '/api/analyze';
    if (item.file) {
      options.body = new FormData();
      options.body.append('files', item.file);
    } else url = '/api/examples/' + item.id + '/analyze';
    function save(value) {
      if (!request.signal.aborted) setResults(prev => ({...prev, [key]:value}));
    }
    api(url + '?mode=' + mode, options).then(data => save({result:data.results[0]})).catch(e => save({error:e.message}));
    return () => request.abort();
  }, [item, health, key, mode, response]);

  function open(photos) {
    setItems(photos); setIndex(0); setResults({}); setError(''); setShowExamples(false);
  }
  function choose(list) {
    const files = Array.from(list);
    if (!files.length) return;
    if (files.length > 8) {setError('Choisissez au maximum 8 images.'); return;}
    if (files.some(f => !['image/png','image/jpeg','image/webp'].includes(f.type))) {setError('Choisissez des images PNG, JPEG ou WebP.'); return;}
    if (files.some(f => f.size > 8*1024*1024)) {setError('La taille maximale est de 8 Mo par image.'); return;}
    open(files.map(file => ({name:file.name, file, url:URL.createObjectURL(file)})));
  }
  useEffect(() => {
    if (!visible) {setDragging(false); return;}
    let depth = 0;
    const hasFiles = e => Array.from(e.dataTransfer.types).includes('Files');
    function enter(e) {if (hasFiles(e)) {e.preventDefault(); depth++; setDragging(true);}}
    function over(e) {if (hasFiles(e)) e.preventDefault();}
    function leave(e) {if (hasFiles(e) && --depth <= 0) {depth=0; setDragging(false);}}
    function drop(e) {if (hasFiles(e)) {e.preventDefault(); depth=0; setDragging(false); choose(e.dataTransfer.files);}}
    const events = {dragenter:enter, dragover:over, dragleave:leave, drop};
    Object.entries(events).forEach(([event, fn]) => window.addEventListener(event, fn));
    return () => Object.entries(events).forEach(([event, fn]) => window.removeEventListener(event, fn));
  }, [visible]);

  const actions = <div className="studio-actions">
    <button className="primary" onClick={() => input.current.click()}>{item?'Ouvrir d’autres photos':'Choisir une photo'}</button>
    <button disabled={!health} aria-expanded={showExamples} onClick={() => setShowExamples(!showExamples)}>Exemples du jeu de test</button>
  </div>;
  return <section className="studio">
    <input className="file-input" ref={input} type="file" multiple accept="image/jpeg,image/png,image/webp" aria-label="Choisir les photos" onChange={e => {choose(e.target.files); e.target.value='';}}/>
    {dragging && <div className="drag-overlay"><h2>Déposez vos photos ici</h2></div>}
    {!item ? <div className="studio-intro"><div>
      <h1>Analyser une<br/>photo de route.</h1>
      <p>Déposez une photo pour y repérer les obstacles.</p>{actions}
      <small>JPEG, PNG ou WebP · Jusqu’à 8 photos de 8 Mo chacune</small>
    </div></div>
    : <div className="editor-heading"><h1>Studio photo</h1>{actions}</div>}
    {error && <p className="error" role="alert">{error}</p>}
    {showExamples && <Examples examples={examples} labels={labels} onSelect={example => open([{...example, name:example.filename}])}/>}
    {item && <>
      <div className="editor-bar"><div role="group" aria-label="Mode d’analyse" className="studio-modes">
        {[['focus','Objet principal'],['vision','Tous les objets']].map(([value,title]) =>
          <button key={value} aria-pressed={mode===value} onClick={() => setMode(value)}>{title}</button>)}
      </div><button onClick={() => open([])}>Fermer les photos</button></div>
      {items.length > 1 && <div className="filmstrip" role="group" aria-label="Photos ouvertes">{items.map((photo,i) =>
        <button key={photo.url} aria-pressed={i===index} onClick={() => setIndex(i)}><img src={photo.url} alt=""/>{photo.name}</button>)}</div>}
      <Photo key={item.url+mode} item={item} result={response?.result} problem={response?.error}
        retry={() => setResults(prev => ({...prev,[key]:null}))}/>
    </>}
  </section>;
}

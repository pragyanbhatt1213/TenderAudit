import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Download, FileText, ZoomIn, ZoomOut } from 'lucide-react';

export default function PageViewer({ source, doc, image }) {
  const { page, top, height } = source;
  const [zoom, setZoom] = useState(1);
  const viewport = useRef(null);
  const mark = useRef(null);
  const [failed, setFailed] = useState(null);
  const center = () => {
    const box = viewport.current;
    if (!box) return;
    if (mark.current) {
      const rect = mark.current.getBoundingClientRect();
      box.scrollTop += rect.top - box.getBoundingClientRect().top - (box.clientHeight - rect.height) / 2;
    } else {
      box.scrollTop = 0;
    }
    box.scrollLeft = (box.scrollWidth - box.clientWidth) / 2;
  };
  useEffect(() => {
    center();
    const resize = new ResizeObserver(center);
    resize.observe(viewport.current);
    resize.observe(viewport.current.firstElementChild);
    return () => resize.disconnect();
  }, [page, top, height, zoom]);

  return (
    <section className="source-panel" aria-label="Source document">
      <div className="source-tools">
        <FileText size={17} /><strong>{doc.name}</strong><span>Page {page}</span>
        <button onClick={() => setZoom(1)} disabled={zoom === 1} aria-label="Fit page width"><ZoomOut size={17} /></button>
        <button onClick={() => setZoom(1.5)} disabled={zoom > 1} aria-label="Zoom in"><ZoomIn size={17} /></button>
        {doc.file && <><a href={doc.file} download aria-label="Download source PDF"><Download size={17} /></a>
        <a href={doc.file + '#page=' + page} target="_blank" rel="noreferrer" aria-label="Open original PDF"><ArrowUpRight size={18} /></a></>}
      </div>
      <div className="paper-scroll" ref={viewport} tabIndex={0}>
        <div className="paper" style={{ width: `${zoom * 100}%` }}>
          {failed === image ? <p role="alert">Page preview unavailable. Check the original PDF.</p> : <img key={image} src={image} onError={() => setFailed(image)} onLoad={center} alt={`${doc.name}, page ${page}`} />}
          {source.height != null && failed !== image && <div className="paper-mark" ref={mark} style={{ top: `${source.top}%`, height: `${source.height}%` }} />}
        </div>
      </div>
    </section>
  );
}


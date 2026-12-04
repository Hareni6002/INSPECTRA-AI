import Icon from './Icons'
import { api, assetUrl } from '../api'

function formatDate(value) {
  if (!value) return '—'
  return new Intl.DateTimeFormat('en', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' }).format(new Date(value))
}

function boxText(item) {
  if (!item.box_xyxy) return 'Bounding box unavailable'
  return `box ${item.box_xyxy.map(value => Math.round(Number(value))).join(', ')}`
}

function measurementText(item) {
  const measurement = item.measurement
  if (!measurement) return 'Pixel measurements unavailable'
  const mask = measurement.mask_area_pixels == null ? 'mask n/a' : `mask ${measurement.mask_area_pixels} px²`
  return `${measurement.box_width_pixels} × ${measurement.box_height_pixels} px · box ${measurement.box_area_pixels} px² · ${mask} · affected ${measurement.affected_area_percent}%`
}

function screeningScore(value) {
  return Math.min(Number(value) || 0, 95)
}

export default function ResultPanel({ result, onReset, onReport, reportBusy }) {
  if (!result) return <section className="result-empty card"><div className="empty-art"><Icon name="scan" size={29}/></div><p className="eyebrow">RESULTS SPACE</p><h3>Your analysis will appear here</h3><p className="muted">Upload an image and run an inspection to see the predicted defect, confidence, and screening severity.</p></section>
  const confidence = Number(result.screening_score ?? screeningScore(result.confidence))
  const detections = result.detections || []
  const annotatedPath = result.annotated_image_url || (result.annotated_image_filename ? `/api/uploads/${result.annotated_image_filename}` : null)
  const imageUrl = annotatedPath ? assetUrl(annotatedPath) : null
  return <section className="result-panel card">
    <div className="section-heading compact"><div><p className="eyebrow">ANALYSIS RESULT</p><h2>Inspection completed</h2></div><span className="success-pill"><Icon name="check" size={14}/> Preliminary response</span></div>
    <div className="result-hero"><div><span className="result-label">PRIMARY CLASSIFICATION</span><h3>{result.predicted_defect}</h3><p>Uncalibrated model screening score, capped at 95% for display</p></div><div className="confidence-ring" style={{ '--progress': `${confidence * 3.6}deg` }}><div><strong>{confidence.toFixed(2)}<small>%</small></strong><span>screening score</span></div></div></div>
    <div className="result-grid"><div><span className="detail-label">PRELIMINARY PIXEL SEVERITY</span><span className={`severity severity-${String(result.preliminary_severity).toLowerCase().replaceAll(' ', '-').replaceAll('/', '-')}`}>{result.preliminary_severity}</span></div><div><span className="detail-label">INSPECTION DATE</span><strong>{formatDate(result.inspection_timestamp)}</strong></div><div className="wide"><span className="detail-label">INSPECTION ID</span><code>{result.inspection_id}</code></div></div>
    {imageUrl && <div className="annotated-result"><div className="detail-label">SPECIALIST BOXES + SEGMENTATION OVERLAY</div><img src={imageUrl} alt="Uploaded building image with preliminary defect boxes and segmentation overlay"/></div>}
    <div className="detection-section"><div className="section-heading compact"><div><p className="eyebrow">OBJECT DETECTION</p><h3>{detections.length ? `${detections.length} prediction${detections.length === 1 ? '' : 's'} retained` : result.detection_status === 'uncertain' ? 'Needs manual review' : 'No defect locations available'}</h3></div>{result.detection_status === 'detected' && <span className="success-pill"><Icon name="check" size={14}/> {result.detection_backend === 'grounding_dino_sam' ? 'DINO + SAM' : 'Specialist YOLO'}</span>}</div>
      {detections.length ? <><div className="detection-summary">{(result.defect_summary || []).map(item => <span key={item.class_name}>{item.class_name}: <b>{item.count}</b></span>)}</div><div className="detection-list">{detections.map((item, index) => <div className="detection-row" key={`${item.model_id || item.model_source || 'detector'}-${item.native_class_name || item.class_name}-${index}`}><span className="detection-index">{String(index + 1).padStart(2, '0')}</span><div><strong>{item.class_name}</strong>{item.native_class_name && item.native_class_name !== item.class_name && <small className="detection-metrics">native: {item.native_class_name}</small>}<small className="detection-metrics">{item.model_source || 'Experimental detector'} · {boxText(item)}</small><small className="detection-metrics">{measurementText(item)}</small><small className="detection-metrics">{item.preliminary_severity || 'Unsupported / Not evaluated'} · {item.segmentation_available ? 'segmentation mask available' : 'bounding box only'} · retained independently</small></div><span className={`severity severity-${String(item.preliminary_severity || 'unsupported').toLowerCase().replaceAll(' ', '-')}`}><b>{item.preliminary_severity || 'Unsupported'}</b><small>{Number(item.confidence).toFixed(2)}%</small></span></div>)}</div></> : <p className="muted detection-message">{result.detection_message || 'No object detector is configured.'}</p>}
      <div className="detection-summary">{Object.entries(result.class_status || {}).map(([name, status]) => <span key={name}>{name}: <b>{status.replace('_', ' ')}</b></span>)}</div>{result.overlap_policy && <p className="muted detection-message">{result.overlap_policy}</p>}
    </div>
    <div className="top-predictions"><div className="detail-label">TOP CLASSIFICATIONS</div>{(result.top_predictions || []).map((item, index) => <div className="prediction-row" key={`${item.defect}-${index}`}><span className="rank">0{index + 1}</span><strong>{item.defect}</strong><div className="prediction-bar"><span style={{ width: `${Number(item.screening_score ?? screeningScore(item.confidence))}%` }}></span></div><b>{Number(item.screening_score ?? screeningScore(item.confidence)).toFixed(2)}%</b></div>)}</div>
    <div className="disclaimer"><strong>Engineering review required</strong><p>Detector outputs are preliminary and unverified. Native model labels are shown alongside conservative INSPECTRA mappings. Confidence does not establish correctness or severity.</p></div><div className="result-actions"><button className="secondary-button" onClick={onReset}>New inspection</button><button className="primary-button" onClick={onReport} disabled={reportBusy}>{reportBusy ? <><span className="spinner"></span>Generating...</> : <><Icon name="download" size={16}/> Generate PDF report</>}</button></div>
  </section>
}

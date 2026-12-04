import { useEffect, useRef, useState } from 'react'
import Icon from './Icons'

const ALLOWED = ['image/jpeg', 'image/png']
const MAX_BYTES = 10 * 1024 * 1024

function validate(candidate) {
  if (!candidate) return 'Choose an image first.'
  if (!ALLOWED.includes(candidate.type)) return 'Use a JPG, JPEG, or PNG image.'
  if (candidate.size > MAX_BYTES) return 'Image must be smaller than 10 MB.'
  return ''
}

export default function UploadPanel({ onAnalyze, busy }) {
  const inputRef = useRef(null)
  const [mode, setMode] = useState('upload')
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [error, setError] = useState('')
  const [showCamera, setShowCamera] = useState(false)
  const choose = (candidate) => {
    const message = validate(candidate)
    if (message) return setError(message)
    setError(''); setFile(candidate); setPreview(URL.createObjectURL(candidate)); setShowCamera(false)
  }
  const clear = () => { setFile(null); setPreview(''); setError(''); if (inputRef.current) inputRef.current.value = '' }
  const openCamera = () => { setError(''); setMode('camera'); setShowCamera(true) }
  return <section className="upload-panel card">
    <div className="section-heading"><div><p className="eyebrow">IMAGE INSPECTION</p><h2>Inspect a building image</h2><p className="muted">Upload a clear image of a building surface for AI-assisted classification.</p></div><span className="step-badge">01 / 02</span></div>
    <div className="input-tabs"><button className={mode === 'upload' ? 'input-tab active' : 'input-tab'} onClick={() => { setMode('upload'); setShowCamera(false) }}><Icon name="upload" size={15}/> Upload image</button><button className={mode === 'camera' ? 'input-tab active' : 'input-tab'} onClick={openCamera}><Icon name="scan" size={15}/> Live camera</button></div>
    <div className={`image-input-stage ${busy ? 'is-analyzing' : ''}`}>{showCamera ? <CameraCapture onUse={choose} onClose={() => { setShowCamera(false); setMode('upload') }} /> : !preview ? <div className="drop-zone" onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); choose(event.dataTransfer.files?.[0]) }} onClick={() => inputRef.current?.click()}><input ref={inputRef} type="file" hidden accept="image/*,.jpg,.jpeg,.png" capture="environment" onChange={(event) => choose(event.target.files?.[0])}/><div className="upload-icon"><Icon name="upload" size={25}/></div><strong>Drop your building image here</strong><span>or <u>browse files</u> from your computer</span><small>JPG, JPEG or PNG · maximum 10 MB</small></div> : <div className="preview-wrap"><img src={preview} alt="Selected building inspection"/><div className="preview-meta"><div><strong>{file.name}</strong><span>{(file.size / 1024 / 1024).toFixed(2)} MB · ready for analysis</span></div><button className="icon-button" onClick={clear} aria-label="Remove selected image"><Icon name="close"/></button></div></div>}{busy && <div className="scan-line" aria-hidden="true"/>}</div>
    {error && <p className="field-error">{error}</p>}
    {busy && <div className="analysis-progress" aria-live="polite"><div className="progress-stage done"><span>01</span><b>Image uploaded</b><i></i></div><div className="progress-connector"></div><div className="progress-stage active"><span><em></em></span><b>AI processing</b><i>Analyzing classification signal</i></div><div className="progress-connector"></div><div className="progress-stage"><span>03</span><b>Classification completed</b></div></div>}
    <div className="upload-footer"><span className="privacy-note"><Icon name="check" size={15}/> Files are processed securely and stored with a generated ID.</span><button className="primary-button" disabled={!file || busy} onClick={() => onAnalyze(file)}>{busy ? <><span className="spinner"></span>Analyzing image...</> : <>Analyze image <Icon name="arrow" size={17}/></>}</button></div>
  </section>
}

function CameraCapture({ onUse, onClose }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const [devices, setDevices] = useState([])
  const [deviceId, setDeviceId] = useState('')
  const [captured, setCaptured] = useState(null)
  const [error, setError] = useState('')
  const [flash, setFlash] = useState(false)
  const start = async (selectedId = '') => {
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera access is not available in this browser. Use the upload option instead.')
      streamRef.current?.getTracks().forEach(track => track.stop())
      const stream = await navigator.mediaDevices.getUserMedia({ video: selectedId ? { deviceId: { exact: selectedId } } : { facingMode: { ideal: 'environment' } }, audio: false })
      streamRef.current = stream
      if (videoRef.current) videoRef.current.srcObject = stream
      const all = await navigator.mediaDevices.enumerateDevices()
      const cameras = all.filter(item => item.kind === 'videoinput')
      setDevices(cameras)
      if (cameras.length && !selectedId) setDeviceId(cameras[0].deviceId)
      setError('')
    } catch (err) { setError(err.name === 'NotAllowedError' ? 'Camera permission was denied. Allow camera access or use image upload.' : err.message || 'Camera is unavailable. Use image upload instead.') }
  }
  useEffect(() => { start(); return () => streamRef.current?.getTracks().forEach(track => track.stop()) }, [])
  const capture = () => {
    const video = videoRef.current; const canvas = canvasRef.current
    if (!video || !canvas || !video.videoWidth) return setError('Camera is not ready yet. Please try again.')
    canvas.width = video.videoWidth; canvas.height = video.videoHeight
    canvas.getContext('2d').drawImage(video, 0, 0)
    setFlash(true); window.setTimeout(() => setFlash(false), 220)
    canvas.toBlob(blob => { if (blob) { const photo = new File([blob], `camera-${Date.now()}.jpg`, { type: 'image/jpeg' }); setCaptured({ file: photo, url: URL.createObjectURL(blob) }) } }, 'image/jpeg', .92)
  }
  return <div className="camera-workspace"><div className="camera-header"><div><strong>Live camera</strong><span>Keep the camera steady and ensure adequate lighting.</span></div><button className="icon-button" onClick={onClose} aria-label="Close camera"><Icon name="close"/></button></div>{captured ? <div className="camera-captured"><img src={captured.url} alt="Captured defect"/><div className="camera-actions"><button className="secondary-button" onClick={() => setCaptured(null)}>Retake photo</button><button className="primary-button" onClick={() => onUse(captured.file)}>Use photo <Icon name="check" size={16}/></button></div></div> : <><div className="camera-frame">{error ? <div className="camera-error"><div className="empty-art small"><Icon name="scan" size={22}/></div><strong>Camera unavailable</strong><span>{error}</span></div> : <video ref={videoRef} autoPlay playsInline muted aria-label="Live camera preview"/>}<div className={`camera-flash ${flash ? 'show' : ''}`}/></div><canvas ref={canvasRef} hidden/><div className="camera-instructions"><span><Icon name="check" size={13}/> Focus on the visible defect</span><span><Icon name="check" size={13}/> Avoid excessive distance</span></div><div className="camera-actions"><button className="secondary-button" onClick={onClose}>Use upload instead</button><button className="primary-button" onClick={capture} disabled={Boolean(error)}>Capture photo <Icon name="scan" size={16}/></button></div></>}{devices.length > 1 && !captured && <label className="camera-select">Camera<select value={deviceId} onChange={event => { setDeviceId(event.target.value); start(event.target.value) }}>{devices.map((device, index) => <option key={device.deviceId} value={device.deviceId}>{device.label || `Camera ${index + 1}`}</option>)}</select></label>}</div>
}

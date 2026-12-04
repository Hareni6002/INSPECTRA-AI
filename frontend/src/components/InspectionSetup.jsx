import { useEffect, useMemo, useState } from 'react'
import Icon from './Icons'

const floorOptions = ['Basement', 'Ground Floor', 'Floor 1', 'Floor 2', 'Floor 3', 'Terrace / Roof']

export function SetupProgress({ step }) {
  return <div className="setup-progress" aria-label={`Inspection setup step ${step} of 3`}>
    {[['building', 'Building'], ['floor', 'Floor'], ['inspection', 'Inspection']].map(([id, label], index) => <div className={`setup-progress-step ${index + 1 <= step ? 'is-active' : ''} ${index + 1 === step ? 'is-current' : ''}`} key={id}><span>{index + 1 < step ? <Icon name="check" size={13}/> : index + 1}</span><strong>{label}</strong>{index < 2 && <i/>}</div>)}
  </div>
}

export function BuildingSelection({ buildings, loading, onSelect, onCreate, error }) {
  const [creating, setCreating] = useState(false)
  const [name, setName] = useState('')
  const [formError, setFormError] = useState('')
  const submit = async (event) => {
    event.preventDefault()
    const trimmed = name.trim()
    if (!trimmed) return setFormError('Enter a building name to continue.')
    setFormError('')
    try { await onCreate(trimmed); setName(''); setCreating(false) } catch (err) { setFormError(err.message) }
  }
  return <section className="setup-card card">
    <div className="setup-heading"><div><p className="eyebrow">STEP 1 · BUILDING</p><h2>Where are you inspecting?</h2><p className="muted">Choose an existing building or add a new one to keep every inspection organized.</p></div><span className="setup-icon"><Icon name="grid" size={23}/></span></div>
    {error && <div className="inline-error">{error}</div>}
    {loading ? <div className="setup-empty">Loading buildings…</div> : buildings.length ? <div className="building-grid">{buildings.map(building => <button className="building-card" key={building.building_id} onClick={() => onSelect(building)}><span className="building-card-icon"><Icon name="grid" size={19}/></span><span className="building-card-copy"><strong>{building.name}</strong><small>{building.inspection_count || 0} inspection{building.inspection_count === 1 ? '' : 's'}</small></span><Icon name="arrow" size={16}/></button>)}</div> : <div className="setup-empty"><span className="empty-art small"><Icon name="grid" size={21}/></span><strong>No buildings yet</strong><span>Create your first building to begin.</span></div>}
    {creating ? <form className="building-form" onSubmit={submit}><label htmlFor="building-name">Building name<input id="building-name" autoFocus value={name} onChange={event => setName(event.target.value)} placeholder="e.g. North Block" maxLength={120}/></label>{formError && <span className="field-error">{formError}</span>}<div className="setup-actions"><button type="button" className="secondary-button" onClick={() => { setCreating(false); setFormError('') }}>Cancel</button><button type="submit" className="primary-button">Add building <Icon name="arrow" size={15}/></button></div></form> : <button className="add-building-button" onClick={() => setCreating(true)}><span>+</span><span><strong>Add new building</strong><small>Create a reusable building record</small></span></button>}
  </section>
}

export function FloorSelection({ building, onBack, onContinue }) {
  const [floor, setFloor] = useState('')
  const [custom, setCustom] = useState(false)
  const [error, setError] = useState('')
  const options = useMemo(() => floorOptions, [])
  const choose = value => { setCustom(false); setFloor(value); setError('') }
  const submit = event => { event.preventDefault(); if (!floor.trim()) return setError('Select or enter a floor before continuing.'); onContinue(floor.trim()) }
  return <section className="setup-card card">
    <div className="setup-heading"><div><p className="eyebrow">STEP 2 · FLOOR</p><h2>Select the inspection level</h2><p className="muted">Building <strong className="context-emphasis">{building.name}</strong> · choose a floor or add a custom label.</p></div><span className="setup-icon"><Icon name="arrow" size={23}/></span></div>
    <form onSubmit={submit}><div className="floor-grid">{options.map(option => <button type="button" className={`floor-card ${floor === option ? 'is-selected' : ''}`} key={option} onClick={() => choose(option)}><span>{floor === option ? <Icon name="check" size={16}/> : <span className="floor-dot"/>}</span><strong>{option}</strong></button>)}</div><button type="button" className={`custom-floor-toggle ${custom ? 'is-open' : ''}`} onClick={() => { setCustom(value => !value); setFloor(''); setError('') }}><span>+</span> Use a custom floor name</button>{custom && <label className="custom-floor-input" htmlFor="custom-floor">Custom floor name<input id="custom-floor" autoFocus value={floor} onChange={event => { setFloor(event.target.value); setError('') }} placeholder="e.g. Mezzanine" maxLength={80}/></label>}{error && <span className="field-error">{error}</span>}<div className="setup-actions"><button type="button" className="secondary-button" onClick={onBack}>Back</button><button type="submit" className="primary-button">Continue to inspection <Icon name="arrow" size={15}/></button></div></form>
  </section>
}

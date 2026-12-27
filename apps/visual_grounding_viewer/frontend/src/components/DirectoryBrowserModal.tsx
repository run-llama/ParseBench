import { useEffect, useState } from 'react'

import { browseDirectory } from '../api/client'
import { formatLastModified } from '../lib/time'
import type { BrowseItem } from '../types/api'

interface DirectoryBrowserModalProps {
  title: string
  initialPath: string
  onClose: () => void
  onSelect: (path: string) => void
}

export function DirectoryBrowserModal({
  title,
  initialPath,
  onClose,
  onSelect,
}: DirectoryBrowserModalProps) {
  const [currentPath, setCurrentPath] = useState('')
  const [parentPath, setParentPath] = useState<string | null>(null)
  const [items, setItems] = useState<BrowseItem[]>([])
  const [pathInput, setPathInput] = useState(initialPath)
  const [request, setRequest] = useState<{ path: string } | null>({ path: initialPath })
  const [error, setError] = useState<string | null>(null)
  const loading = request !== null

  const loadDirectory = (path: string) => {
    setPathInput(path)
    setError(null)
    setRequest({ path })
  }

  useEffect(() => {
    if (!request) return
    const controller = new AbortController()
    const { path } = request

    const load = async () => {
      try {
        const response = await browseDirectory(path, controller.signal)
        if (!response) return
        setCurrentPath(response.current)
        setParentPath(response.parent)
        setItems(response.items)
        setPathInput((input) => (input === path ? response.current : input))
      } catch (loadError) {
        setError(loadError instanceof Error ? loadError.message : String(loadError))
      }
      setRequest(null)
    }

    void load()
    return () => controller.abort()
  }, [request])

  const onConfirm = () => {
    const selected = pathInput.trim()
    if (!selected) {
      setError('Select or enter a directory path.')
      return
    }
    onSelect(selected)
    onClose()
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(event) => event.stopPropagation()}>
        <header className="modal-header">
          <h3>{title}</h3>
          <button onClick={onClose} className="modal-close" aria-label="Close directory browser">
            Close
          </button>
        </header>

        <div className="modal-controls">
          <button onClick={() => (parentPath ? loadDirectory(parentPath) : null)} disabled={!parentPath}>
            Up
          </button>
          <input
            type="text"
            value={pathInput}
            onChange={(event) => setPathInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                loadDirectory(pathInput)
              }
            }}
          />
          <button onClick={() => loadDirectory(pathInput)}>Go</button>
        </div>

        {error ? <div className="error-box">{error}</div> : null}

        <div className="modal-body">
          {loading ? <p className="muted">Loading directories…</p> : null}
          {!loading && items.length === 0 ? <p className="muted">No subdirectories found.</p> : null}
          {!loading && items.length > 0 ? (
            <ul className="browse-list">
              {items.map((item) => (
                <li key={item.path}>
                  <button
                    className={pathInput === item.path ? 'browse-item selected' : 'browse-item'}
                    onClick={() => setPathInput(item.path)}
                    onDoubleClick={() => loadDirectory(item.path)}
                  >
                    <span className="browse-item-name">{item.name}</span>
                    <span className="document-meta">
                      <span className="document-timestamp" title={new Date(item.last_modified_ms).toLocaleString()}>
                        {formatLastModified(item.last_modified_ms)}
                      </span>
                      <span className="document-detail-row">DIR</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          ) : null}
        </div>

        <footer className="modal-footer">
          <span className="muted modal-current-path" title={currentPath}>
            {currentPath}
          </span>
          <div className="modal-actions">
            <button onClick={onClose}>Cancel</button>
            <button onClick={onConfirm}>Select</button>
          </div>
        </footer>
      </div>
    </div>
  )
}

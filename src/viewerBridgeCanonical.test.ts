import { existsSync, readFileSync } from 'fs'
import { dirname, join } from 'path'
import { fileURLToPath } from 'url'
import { describe, expect, it } from 'vitest'

// Canonical bridge: Overseer serves one shared bridge.js beside the App page. This repo must not keep a
// forked copy under viewer/ — index.html still requests bridge.js so the host can answer that path.

const here = dirname(fileURLToPath(import.meta.url))
const viewerDir = join(here, '..', 'viewer')
const indexHtml = readFileSync(join(viewerDir, 'index.html'), 'utf8')

describe('canonical Overseer bridge (no local copy)', () => {
  it('does not ship a forked viewer/bridge.js', () => {
    expect(existsSync(join(viewerDir, 'bridge.js'))).toBe(false)
  })

  it('loads bridge.js from beside the page so the host can serve the shared one', () => {
    expect(indexHtml).toMatch(/src="bridge\.js/)
  })
})

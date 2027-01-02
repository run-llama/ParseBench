import { afterEach, describe, expect, it, vi } from 'vitest'

import { browseDirectory } from './client'

afterEach(() => vi.unstubAllGlobals())

describe('browseDirectory', () => {
  it('ignores a late directory even if the response was already on its way', async () => {
    const listing = { current: '/cases', parent: '/', items: [] }
    const fetch = vi.fn<typeof globalThis.fetch>()
      .mockResolvedValueOnce(Response.json({ ...listing, current: '/results' }))
      .mockResolvedValueOnce(Response.json(listing))
    vi.stubGlobal('fetch', fetch)
    const first = new AbortController()
    const stale = browseDirectory('/results', first.signal)
    first.abort()
    const latest = browseDirectory('/cases', new AbortController().signal)

    expect(await latest).toEqual(listing)
    expect(await stale).toBeNull()
    expect(fetch.mock.calls[0][1]?.signal).toBe(first.signal)
  })

  it('suppresses errors from a cancelled request but reports current failures', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('Unable to browse')))
    const request = new AbortController()
    const stale = browseDirectory('/results', request.signal)
    request.abort()

    expect(await stale).toBeNull()
    await expect(browseDirectory('/cases', new AbortController().signal)).rejects.toThrow('Unable to browse')
  })
})

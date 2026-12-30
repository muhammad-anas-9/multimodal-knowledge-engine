'use client'

import { useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'
import {
  clearKnowledgeBase,
  deleteDocument,
  listDocuments,
  uploadDocument,
  type IndexedDocument,
  type UploadJob,
} from '@/lib/api'
import { closePdf } from '@/lib/pdf'

// A small fictional report with text, a table and a chart, so visitors can try
// the app without a document of their own. Lives in public/sample/.
export const SAMPLE_DOCUMENT = {
  url: '/sample/harbor-bean-coffee-2026-report.pdf',
  fileName: 'harbor-bean-coffee-2026-report.pdf',
}

const errorMessage = (error: unknown, fallback: string) => (error instanceof Error ? error.message : fallback)

/** Documents, uploads and clearing for this device, shared by the sidebar and the chat's empty state. */
export function useKnowledgeBase(deviceId: string, onCleared: () => void) {
  const [documents, setDocuments] = useState<IndexedDocument[]>([])
  const [documentsLoaded, setDocumentsLoaded] = useState(false)
  // The last document added in this visit, so the chat can introduce it.
  const [addedDocument, setAddedDocument] = useState<IndexedDocument | null>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadStatus, setUploadStatus] = useState<UploadJob['status'] | null>(null)
  const [uploadDetail, setUploadDetail] = useState<string | null>(null)
  const [uploadingName, setUploadingName] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [clearing, setClearing] = useState(false)

  useEffect(() => {
    if (!deviceId) return
    listDocuments()
      .then((loaded) => {
        setDocuments(loaded)
        setDocumentsLoaded(true)
      })
      .catch((error) => console.error('Could not load documents:', error))
  }, [deviceId])

  const upload = useCallback(
    async (file: File) => {
      if (uploading) return
      setUploading(true)
      setUploadingName(file.name)
      setUploadError(null)
      try {
        if (!deviceId) throw new Error('Your session is still starting. Please try again in a moment.')
        const result = await uploadDocument(file, (status, detail) => {
          setUploadStatus(status)
          setUploadDetail(detail ?? null)
        })
        if (result.status === 'duplicate') {
          toast.info(`${result.document.file_name} is already in your knowledge base.`)
        } else if (result.document.note) {
          toast.warning(`${result.document.file_name} is ready, but some images are missing.`, {
            description: result.document.note,
            duration: 10_000,
          })
        } else {
          toast.success(`${result.document.file_name} is indexed and ready.`, {
            description: result.document.summary ? 'The chat has a summary and questions to start with.' : undefined,
          })
        }
        setDocuments((prev) => [...prev.filter((d) => d.doc_id !== result.document.doc_id), result.document])
        if (result.status === 'done') setAddedDocument(result.document)
        setDocuments(await listDocuments())
        setDocumentsLoaded(true)
      } catch (error) {
        const message = errorMessage(error, 'Upload failed. Please try again.')
        setUploadError(message)
        toast.error(message)
      } finally {
        setUploading(false)
        setUploadStatus(null)
        setUploadDetail(null)
        setUploadingName(null)
      }
    },
    [deviceId, uploading]
  )

  const uploadSample = useCallback(async () => {
    try {
      const response = await fetch(SAMPLE_DOCUMENT.url)
      if (!response.ok) throw new Error('Could not load the sample document.')
      const blob = await response.blob()
      await upload(new File([blob], SAMPLE_DOCUMENT.fileName, { type: 'application/pdf' }))
    } catch (error) {
      toast.error(errorMessage(error, 'Could not load the sample document.'))
    }
  }, [upload])

  const remove = useCallback(async (doc: IndexedDocument) => {
    setDeletingId(doc.doc_id)
    try {
      await deleteDocument(doc.doc_id)
      closePdf(doc.doc_id)
      setDocuments((prev) => prev.filter((d) => d.doc_id !== doc.doc_id))
      toast.success(`Removed ${doc.file_name}.`)
    } catch (error) {
      toast.error(errorMessage(error, 'Could not remove the document.'))
    } finally {
      setDeletingId(null)
    }
  }, [])

  const clear = useCallback(async () => {
    setClearing(true)
    setUploadError(null)
    try {
      if (!deviceId) throw new Error('Your session is still starting. Please try again in a moment.')
      await clearKnowledgeBase()
      closePdf()
      localStorage.removeItem('chat_history')
      setDocuments([])
      setAddedDocument(null)
      onCleared()
      toast.success('Knowledge base cleared.')
    } catch (error) {
      toast.error(errorMessage(error, 'Could not clear the knowledge base.'))
    } finally {
      setClearing(false)
    }
  }, [deviceId, onCleared])

  return {
    documents,
    documentsLoaded,
    addedDocument,
    uploading,
    uploadStatus,
    uploadDetail,
    uploadingName,
    uploadError,
    deletingId,
    clearing,
    upload,
    uploadSample,
    remove,
    clear,
  }
}

export type KnowledgeBase = ReturnType<typeof useKnowledgeBase>

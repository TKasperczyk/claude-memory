// Similarity thresholds - defaults that can be overridden via settings.
export const SIMILARITY_THRESHOLDS = {
  /** Threshold for deduplication during extraction (insert vs update). */
  EXTRACTION_DEDUP: 0.85,
  /** Threshold for consolidation/merge in maintenance. */
  CONSOLIDATION: 0.75,
  /** Threshold for finding similar memories in review (broader search). */
  REVIEW_SIMILAR: 0.5,
  /** Threshold to flag as potential duplicate in review. */
  REVIEW_DUPLICATE_WARNING: 0.8
} as const

// Shared persisted-row field length limits across LanceDB, SQLite, and migration tooling.
export const CONTENT_MAX_LENGTH = 16384
export const EXACT_TEXT_MAX_LENGTH = 4096
export const SEARCH_TEXT_MAX_LENGTH = 8192
export const SOURCE_SESSION_ID_MAX_LENGTH = 128
export const SOURCE_EXCERPT_MAX_LENGTH = 4000

export const MEMORY_MERGE_GUIDANCE = 'Merge only compatible claims about the same fact under the same applicable conditions. Preserve qualifications, uncertainty, and supporting evidence. A demonstrated correction supersedes the earlier claim. Keep claims with distinct conditions, competing explanations, or unresolved contradictions separate.'
export const DISCOVERY_REWRITE_GUIDANCE = "When rewriting a discovery's what, include updated supporting evidence and explicit confidence. Promote a discovery to verified only with new supporting evidence."

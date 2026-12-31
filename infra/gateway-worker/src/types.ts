export interface Env {
  ALLOWED_ORIGINS?: string;
  ALLOWED_PUBLIC_ORIGIN?: string;
  PUBLIC_BUCKET_BASE_URL: string;
  S3_ENDPOINT: string;
  S3_REGION: string;
  STAGING_BUCKET: string;
  STAGING_S3_ACCESS_KEY_ID: string;
  STAGING_S3_SECRET_ACCESS_KEY: string;
  PREVIEW_HMAC_SECRET: string;
  INTERNAL_CI_SECRET: string;
  SUBMISSION_LIMITS: KVNamespace;
  MIN_ACCOUNT_AGE_DAYS?: string;
  MAX_SUBMISSIONS_PER_USER_DAY?: string;
  MAX_SUBMISSIONS_PER_IP_DAY?: string;
  ALLOW_ANONYMOUS_SUBMISSIONS?: string;
  ANON_POW_DIFFICULTY?: string;
  MAX_ANON_SUBMISSIONS_PER_IP_DAY?: string;
  MAX_GLOBAL_DAILY_BYTES?: string;
  GITHUB_APP_ID: string;
  GITHUB_APP_INSTALLATION_ID: string;
  GITHUB_APP_PRIVATE_KEY: string;
  LIBRARY_REPO_OWNER: string;
  LIBRARY_REPO_NAME: string;
}

export interface UploadFile {
  path: string;
  size: number;
  sha256: string;
  content_type: string;
}

export interface PreviewIndex {
  head_sha: string;
  slug: string;
  staging_id: string;
  files: Record<string, unknown>;
}

export interface SubmissionManifest extends Record<string, unknown> {
  staging_id: string;
  slug: string;
  revision: string;
  canonical_key: string;
  files: UploadFile[];
  contributor: { github_login: string | null };
}

export class HttpError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

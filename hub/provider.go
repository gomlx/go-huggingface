package hub

import (
	"context"
	"os"
	"path"
	"strings"
)

// Provider identifies the remote model hub backing a Repo.
type Provider string

const (
	// ProviderHuggingFace is the default Hugging Face Hub (https://huggingface.co).
	ProviderHuggingFace Provider = "hf"

	// ProviderModelScope is ModelScope International (https://www.modelscope.ai).
	ProviderModelScope Provider = "ms"

	// ProviderModelScopeCN is ModelScope China (https://www.modelscope.cn).
	ProviderModelScopeCN Provider = "ms-cn"
)

const (
	// DefaultHuggingFaceEndpoint is the default Hugging Face Hub endpoint URL.
	DefaultHuggingFaceEndpoint = "https://huggingface.co"

	// DefaultModelScopeEndpoint is the default ModelScope International endpoint URL.
	DefaultModelScopeEndpoint = "https://www.modelscope.ai"

	// DefaultModelScopeCNEndpoint is the default ModelScope China endpoint URL.
	DefaultModelScopeCNEndpoint = "https://www.modelscope.cn"
)

// DefaultModelScopeCacheDir returns the default cache directory for ModelScope International repos.
//
// If the MODELSCOPE_CACHE environment variable is set, it is returned directly.
// Otherwise it uses ${XDG_CACHE_HOME}/modelscope/hub (or ~/.cache/modelscope/hub).
func DefaultModelScopeCacheDir() string {
	if v := os.Getenv("MODELSCOPE_CACHE"); v != "" {
		return v
	}
	cacheDir := getEnvOr("XDG_CACHE_HOME", path.Join(os.Getenv("HOME"), ".cache"))
	return path.Join(cacheDir, "modelscope", "hub")
}

// DefaultModelScopeCNCacheDir returns the default cache directory for ModelScope China repos.
//
// Separating the cache from ModelScope International avoids info/commit-hash collisions when the
// international (.ai) and China (.cn) registries serve different revisions for the same model ID.
//
// If the MODELSCOPE_CN_CACHE environment variable is set, it is returned directly.
// Otherwise it uses ${XDG_CACHE_HOME}/modelscope-cn/hub (or ~/.cache/modelscope-cn/hub).
func DefaultModelScopeCNCacheDir() string {
	if v := os.Getenv("MODELSCOPE_CN_CACHE"); v != "" {
		return v
	}
	cacheDir := getEnvOr("XDG_CACHE_HOME", path.Join(os.Getenv("HOME"), ".cache"))
	return path.Join(cacheDir, "modelscope-cn", "hub")
}

// remoteProvider encapsulates hub-specific API endpoints, defaults, metadata normalization, and file resolution.
type remoteProvider interface {
	id() Provider
	displayName() string
	specPrefix() string
	authErrorHint() string

	defaultEndpoint() string
	defaultRevision() string
	defaultAuthToken() string
	defaultCacheDir() string

	// fetchRepoInfo downloads (or updates) repository metadata and file listings into infoFilePath
	// as a normalized RepoInfo JSON document, and returns the decoded RepoInfo.
	fetchRepoInfo(ctx context.Context, r *Repo, infoFilePath string, forceDownload bool) (*RepoInfo, error)

	// fileURL returns the download URL for fileName at the resolved commitHash.
	fileURL(r *Repo, commitHash, fileName string) string

	// resolveFileMetadata returns the content-addressed blob key (ETag/SHA-256) and file size (if known)
	// for fileName before downloading the blob.
	resolveFileMetadata(ctx context.Context, r *Repo, fileURL, fileName string) (etag string, size int64, err error)
}

func providerImpl(p Provider) remoteProvider {
	switch p {
	case ProviderModelScope:
		return modelScopeProvider{china: false}
	case ProviderModelScopeCN:
		return modelScopeProvider{china: true}
	default:
		return huggingFaceProvider{}
	}
}

// parseProviderPrefix checks if spec begins with a recognized "<provider>://" URI prefix.
// Supported prefixes (case-insensitive):
//   - "hf://", "huggingface://" -> ProviderHuggingFace
//   - "ms://", "modelscope://" -> ProviderModelScope
//   - "ms-cn://", "modelscope-cn://" -> ProviderModelScopeCN
func parseProviderPrefix(spec string) (provider Provider, rest string, hasPrefix bool) {
	scheme, after, ok := strings.Cut(spec, "://")
	if !ok {
		return ProviderHuggingFace, spec, false
	}
	switch strings.ToLower(scheme) {
	case "hf", "huggingface":
		return ProviderHuggingFace, after, true
	case "ms", "modelscope":
		return ProviderModelScope, after, true
	case "ms-cn", "modelscope-cn":
		return ProviderModelScopeCN, after, true
	default:
		return ProviderHuggingFace, spec, false
	}
}

// ParseRepoSpecWithProvider parses a repository specification of the form:
//
//	[<provider>://]<repoID>[@<revision>][:<variant>]
//
// Supported provider prefixes (case-insensitive):
//   - "hf://", "huggingface://" -> ProviderHuggingFace (default when omitted)
//   - "ms://", "modelscope://" -> ProviderModelScope (https://www.modelscope.ai)
//   - "ms-cn://", "modelscope-cn://" -> ProviderModelScopeCN (https://www.modelscope.cn)
//
// Examples:
//   - "Qwen/Qwen3.5-4B" -> (ProviderHuggingFace, "Qwen/Qwen3.5-4B", "", "")
//   - "ms://Qwen/Qwen3-0.6B" -> (ProviderModelScope, "Qwen/Qwen3-0.6B", "", "")
//   - "ms-cn://unsloth/Qwen3.5-4B-GGUF@master:Q4_K_M" -> (ProviderModelScopeCN, "unsloth/Qwen3.5-4B-GGUF", "master", "Q4_K_M")
//   - "modelscope://Qwen/Qwen3-0.6B:Q8_0" -> (ProviderModelScope, "Qwen/Qwen3-0.6B", "", "Q8_0")
func ParseRepoSpecWithProvider(spec string) (provider Provider, repoID, revision, variant string) {
	var rest string
	provider, rest, _ = parseProviderPrefix(spec)
	left, v, hasColon := strings.Cut(rest, ":")
	if hasColon {
		variant = v
	}
	id, rev, hasAt := strings.Cut(left, "@")
	repoID = id
	if hasAt {
		revision = rev
	}
	return provider, repoID, revision, variant
}

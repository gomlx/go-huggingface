package hub

import (
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"path"
	"strings"

	"github.com/gomlx/go-huggingface/internal/downloader"
	"github.com/gomlx/go-huggingface/internal/files"
	"github.com/pkg/errors"
)

// Repo from which one wants to download files. Create it with New.
type Repo struct {
	// ID of the Repo may include owner/model. E.g.: google/gemma-2-2b-it
	ID string

	// provider implements hub-specific API endpoints, defaults, and metadata normalization.
	provider remoteProvider

	// endpoint is the hub base URL (e.g. "https://huggingface.co", "https://www.modelscope.ai").
	endpoint string

	// repoType of the repository, usually RepoTypeModel.
	repoType RepoType

	// revision to download, defaults to the provider's default branch ("main" on Hugging Face,
	// "master" on ModelScope), or a commit hash / tag.
	revision string

	// variant optionally identifies a specific sub-version or file within the repository
	// (e.g. a GGUF quantization tag like "Q4_K_M" or filename parsed from "owner/repo:variant").
	// hub itself does not filter files by variant; higher-level packages (such as models/gguf)
	// read Variant() to select the matching artifact.
	variant string

	// authToken is the authentication token to be used when downloading the files.
	authToken string

	// Track which fields were explicitly configured by the caller so WithProvider only updates defaults.
	explicitEndpoint bool
	explicitRevision bool
	explicitAuth     bool
	explicitCacheDir bool

	// Verbosity: 0 for quiet operation; 1 for information about progress; 2 and higher for debugging.
	Verbosity int

	// MaxParallelDownload indicates how many files to download at the same time. Default is 20.
	// If set to <= 0 it will download all files in parallel.
	// Set to 1 to make downloads sequential.
	MaxParallelDownload int

	// cacheDir is where to store the downloaded files.
	cacheDir string

	// localDir, if not empty, puts the Repo in local-directory mode: no network access is made,
	// files are read directly from this directory instead of the HuggingFace cache. See NewLocal.
	localDir string

	// embedFS, if not nil, puts the Repo in embedded-filesystem mode: no network access is made,
	// files are read from this fs.FS (e.g. //go:embed). See NewEmbed.
	embedFS     fs.FS
	embedSubDir string

	// Info about the Repo in HuggingFace, including the list of files.
	// It is only available after DownloadInfo is called.
	info *RepoInfo

	// extraBlobsInfo triggers adding the parameter "?blobs=true" to the request for info, which
	// exposes the underlying Git and LFS metadata for the repository's files use by HuggingFace Hub.
	extraBlobsInfo bool

	downloadManager *downloader.Manager

	useProgressBar bool
	progressWriter io.Writer
}

// ParseRepoSpec parses a repository specification of the form:
//
//	[<provider>://]<repoID>[@<revision>][:<variant>]
//
// Any recognized provider prefix ("hf://", "huggingface://", "ms://", "modelscope://",
// "ms-cn://", "modelscope-cn://") is stripped from repoID. Use [ParseRepoSpecWithProvider]
// if you also need the parsed [Provider].
//
// For example:
//   - "Qwen/Qwen3.5-4B" -> ("Qwen/Qwen3.5-4B", "", "")
//   - "ms://Qwen/Qwen3-0.6B" -> ("Qwen/Qwen3-0.6B", "", "")
//   - "unsloth/Qwen3.5-4B-GGUF:Q4_K_M" -> ("unsloth/Qwen3.5-4B-GGUF", "", "Q4_K_M")
//   - "ms-cn://unsloth/Qwen3.5-4B-GGUF@master:UD-Q4_K_XL" -> ("unsloth/Qwen3.5-4B-GGUF", "master", "UD-Q4_K_XL")
//   - "Qwen/Qwen3.5-4B@a1b2c3d" -> ("Qwen/Qwen3.5-4B", "a1b2c3d", "")
//
// Because repository IDs only contain [A-Za-z0-9._-/], neither '@' nor ':' can
// collide with a valid repo ID.
func ParseRepoSpec(spec string) (repoID, revision, variant string) {
	_, repoID, revision, variant = ParseRepoSpecWithProvider(spec)
	return repoID, revision, variant
}

func newWithProvider(spec string, defaultProvider Provider) *Repo {
	parsedProvider, rest, hasPrefix := parseProviderPrefix(spec)
	p := defaultProvider
	if hasPrefix {
		p = parsedProvider
	}
	_, repoID, revision, variant := ParseRepoSpecWithProvider(rest)
	impl := providerImpl(p)

	explicitRev := revision != ""
	if revision == "" {
		revision = impl.defaultRevision()
	}
	return &Repo{
		ID:                  repoID,
		provider:            impl,
		endpoint:            impl.defaultEndpoint(),
		repoType:            RepoTypeModel,
		revision:            revision,
		variant:             variant,
		authToken:           impl.defaultAuthToken(),
		explicitRevision:    explicitRev,
		cacheDir:            impl.defaultCacheDir(),
		Verbosity:           1,
		MaxParallelDownload: 20, // At most 20 parallel downloads.
		extraBlobsInfo:      true,
		useProgressBar:      true,
	}
}

// New creates a reference to a remote model repository given its id.
//
// By default it targets Hugging Face Hub (https://huggingface.co) and uses the cache directory
// in ${XDG_CACHE_HOME}/huggingface/hub (or ~/.cache/huggingface/hub), shared with Python's
// huggingface_hub library.
//
// The id typically includes owner/model (e.g. "google/gemma-2-2b-it"), and may optionally specify a
// hub provider prefix, git revision, and/or variant using the form:
//
//	[<provider>://]<owner>/<model>[@<revision>][:<variant>]
//
// Supported provider prefixes:
//   - "hf://", "huggingface://" (default when omitted) -> Hugging Face Hub (default branch "main")
//   - "ms://", "modelscope://" -> ModelScope International (https://www.modelscope.ai, default branch "master")
//   - "ms-cn://", "modelscope-cn://" -> ModelScope China (https://www.modelscope.cn, default branch "master")
//
// Examples:
//   - "Qwen/Qwen3-0.6B"
//   - "unsloth/Qwen3.5-4B-GGUF:Q4_K_M"
//   - "ms://Qwen/Qwen3-0.6B"
//   - "ms-cn://unsloth/Qwen3.5-4B-GGUF@master:UD-Q4_K_XL"
//
// See [ParseRepoSpecWithProvider], [NewModelScope], [NewModelScopeCN], [Repo.WithProvider],
// [Repo.WithRevision], and [Repo.WithVariant].
//
// If the model is already in cache, no network communication is issued. To force a check for an
// update, call DownloadInfo(true): if the revision has been updated, the cache is updated and
// changed model files are re-downloaded as requested.
//
// It defaults to RepoTypeModel; change it with Repo.WithType.
// Authentication defaults to HF_TOKEN for Hugging Face or MODELSCOPE_API_TOKEN (fallback MODELSCOPE_SDK_TOKEN)
// for ModelScope, and can be overridden with Repo.WithAuth.
func New(id string) *Repo {
	return newWithProvider(id, ProviderHuggingFace)
}

// NewModelScope creates a reference to a ModelScope International repository (https://www.modelscope.ai).
//
// Equivalent to calling New("ms://" + id). If id already specifies a provider prefix (such as
// "ms-cn://..."), that explicit prefix takes precedence.
func NewModelScope(id string) *Repo {
	return newWithProvider(id, ProviderModelScope)
}

// NewModelScopeCN creates a reference to a ModelScope China repository (https://www.modelscope.cn).
//
// Equivalent to calling New("ms-cn://" + id). Uses a separate cache directory (~/.cache/modelscope-cn/hub)
// so international (.ai) and China (.cn) revisions never collide.
func NewModelScopeCN(id string) *Repo {
	return newWithProvider(id, ProviderModelScopeCN)
}

// Provider returns the remote hub provider configured for this Repo.
func (r *Repo) Provider() Provider {
	if r.provider == nil {
		return ProviderHuggingFace
	}
	return r.provider.id()
}

// WithProvider switches the remote hub provider (e.g. ProviderHuggingFace, ProviderModelScope,
// ProviderModelScopeCN). Any defaults not explicitly overridden via WithEndpoint, WithRevision,
// WithAuth, or WithCacheDir are updated to match the new provider.
func (r *Repo) WithProvider(p Provider) *Repo {
	impl := providerImpl(p)
	r.provider = impl
	if !r.explicitEndpoint {
		r.endpoint = impl.defaultEndpoint()
	}
	if !r.explicitRevision {
		r.revision = impl.defaultRevision()
	}
	if !r.explicitAuth {
		r.authToken = impl.defaultAuthToken()
	}
	if !r.explicitCacheDir {
		r.cacheDir = impl.defaultCacheDir()
	}
	r.info = nil
	r.downloadManager = nil
	return r
}

// WithAuth sets the authentication token to use during downloads.
//
// Setting it to empty ("") is the same as resetting and not using authentication.
func (r *Repo) WithAuth(authToken string) *Repo {
	r.authToken = authToken
	r.explicitAuth = true
	if r.downloadManager != nil {
		r.downloadManager.WithAuthToken(authToken)
	}
	return r
}

// WithType sets the repository type to use during downloads.
func (r *Repo) WithType(repoType RepoType) *Repo {
	r.repoType = repoType
	return r
}

// WithEndpoint sets the hub endpoint URL to use (trailing "/" is trimmed).
// Default is "https://huggingface.co" (or HF_ENDPOINT) for Hugging Face,
// "https://www.modelscope.ai" (or MODELSCOPE_ENDPOINT / MODELSCOPE_DOMAIN) for ModelScope,
// and "https://www.modelscope.cn" (or MODELSCOPE_CN_ENDPOINT) for ModelScope CN.
func (r *Repo) WithEndpoint(endpoint string) *Repo {
	r.endpoint = strings.TrimSuffix(endpoint, "/")
	r.explicitEndpoint = true
	return r
}

// Endpoint returns the configured remote hub endpoint URL for this Repo.
func (r *Repo) Endpoint() string {
	return r.endpoint
}

// WithExtraBlobsInfo sets whether to retrieve the underlying Git and LFS metadata for the repository's files.
// This includes file sizes.
//
// Default true. Set this to false to save some bandwidth if only donwloading the info.
func (r *Repo) WithExtraBlobsInfo(extraBlobsInfo bool) *Repo {
	r.extraBlobsInfo = extraBlobsInfo
	return r
}

// WithRevision sets the revision to use for this Repo (defaults to "main" on Hugging Face or
// "master" on ModelScope), and can be set to a branch, tag, or commit-hash value.
func (r *Repo) WithRevision(revision string) *Repo {
	if r.revision != revision {
		r.info = nil
	}
	r.revision = revision
	r.explicitRevision = true
	return r
}

// Revision returns the configured git revision (branch, tag, or commit hash) for this Repo.
func (r *Repo) Revision() string {
	return r.revision
}

// WithVariant sets an optional variant selector within the repository (for example, a GGUF
// quantization tag like "Q4_K_M" or a specific filename).
//
// This can also be specified inline in [New] via "<owner>/<repo>:<variant>".
func (r *Repo) WithVariant(variant string) *Repo {
	r.variant = variant
	return r
}

// Variant returns the optional variant selector configured for this Repo (or "" if unset).
func (r *Repo) Variant() string {
	return r.variant
}

// WithCacheDir sets the cacheDir to the given directory.
//
// The default is provider-specific: DefaultCacheDir for Hugging Face,
// DefaultModelScopeCacheDir for ModelScope, and DefaultModelScopeCNCacheDir for ModelScope CN.
func (r *Repo) WithCacheDir(cacheDir string) *Repo {
	newCacheDir, err := files.ReplaceTildeInDir(cacheDir)
	if err == nil {
		r.cacheDir = path.Clean(newCacheDir)
		r.explicitCacheDir = true
	} else {
		log.Printf("Failed to resolve directory for %q: %+v", cacheDir, err)
	}
	return r
}

// WithDownloadManager sets the downloader.Manager to use for download.
// This is not needed, one will be created automatically if one is not set.
// This is useful when downloading multiple Repos simultaneously, to coordinate limits by sharing the download manager.
func (r *Repo) WithDownloadManager(manager *downloader.Manager) *Repo {
	r.downloadManager = manager
	return r
}

// WithProgressBar configures the usage of progress bar during download. Defaults to true.
func (r *Repo) WithProgressBar(useProgressBar bool) *Repo {
	r.useProgressBar = useProgressBar
	return r
}

// ProgressBar returns whether download progress output is enabled
// (requires both Verbosity > 0 and WithProgressBar(true)).
func (r *Repo) ProgressBar() bool {
	return r.Verbosity > 0 && r.useProgressBar
}

// progressOut returns the writer to use for progress output (defaults to os.Stdout).
func (r *Repo) progressOut() io.Writer {
	if r.progressWriter != nil {
		return r.progressWriter
	}
	return os.Stdout
}

// effectiveProvider returns r.provider, defaulting to huggingFaceProvider if nil.
func (r *Repo) effectiveProvider() remoteProvider {
	if r.provider == nil {
		return huggingFaceProvider{}
	}
	return r.provider
}

// repoLabel returns a human-readable header label for this repository (e.g. `Hugging Face repo "google/gemma-2-2b"`
// or `ModelScope repo "Qwen/Qwen3-0.6B"`).
func (r *Repo) repoLabel() string {
	name := r.effectiveProvider().displayName()
	switch r.repoType {
	case RepoTypeDataset:
		return fmt.Sprintf("%s dataset %q", name, r.ID)
	case RepoTypeSpace:
		return fmt.Sprintf("%s space %q", name, r.ID)
	default:
		return fmt.Sprintf("%s repo %q", name, r.ID)
	}
}

// flatFolderName returns a serialized version of a hf.co repo name and type, safe for disk storage
// as a single non-nested folder.
//
// Based on github.com/huggingface/huggingface_hub repo_folder_name.
func (r *Repo) flatFolderName() string {
	parts := []string{string(r.repoType)}
	parts = append(parts, strings.Split(r.ID, "/")...)
	return strings.Join(parts, RepoIdSeparator)
}

// repoCacheDir joins cacheDir and flatFolderName to return the cache subdirectory for the repository.
// It also creates the directory, and returns an error if creation failed.
//
// In local-directory mode (see NewLocal), it instead returns the local directory, and doesn't create anything.
func (r *Repo) repoCacheDir() (string, error) {
	if r.IsLocal() {
		return r.localDir, nil
	}
	dir := path.Join(r.cacheDir, r.flatFolderName())
	err := os.MkdirAll(dir, DefaultDirCreationPerm)
	if err != nil {
		return "", errors.Wrapf(err, "while creating cache directory %q", dir)
	}
	return dir, nil
}

// CacheDir returns the cache subdirectory for the repository.
// It creates the directory if it doesn't exist.
//
// In local-directory mode (see NewLocal), it returns the local directory instead.
func (r *Repo) CacheDir() (string, error) {
	return r.repoCacheDir()
}

// FileURL returns the URL from which to download the file from the remote hub.
//
// Usually, not used directly (use DownloadFile instead), but in case someone needs for debugging.
//
// It returns an error if the Repo is in local-directory mode (see NewLocal), since there is no remote URL.
func (r *Repo) FileURL(fileName string) (string, error) {
	if r.IsLocal() {
		return "", errors.Errorf("repository %q is in local-directory mode (dir %q): it has no remote URL", r.ID, r.localDir)
	}
	commitHash, err := r.readCommitHashForRevision()
	if err != nil {
		return "", err
	}
	return r.effectiveProvider().fileURL(r, commitHash, fileName), nil
}

// isCommitHash returns whether revision is a 40-character hexadecimal git commit hash.
func isCommitHash(revision string) bool {
	if len(revision) != 40 {
		return false
	}
	for _, c := range revision {
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

// readCommitHashForRevision finds the commit-hash for the revision, it should already be written to disk.
// The revision can be itself a commit-hash, in which case it is returned directly.
//
// repoCacheDir is returned by Repo.repoCacheDir().
func (r *Repo) readCommitHashForRevision() (string, error) {
	if isCommitHash(r.revision) {
		return r.revision, nil
	}
	err := r.DownloadInfo(false)
	if err != nil {
		return "", err
	}
	return r.info.CommitHash, nil
}

// repoSnapshotsDir returns the snapshots directory for this repo at its revision.
//
// It is not used, and returns an error, in local-directory mode (see NewLocal).
func (r *Repo) repoSnapshotsDir() (string, error) {
	if r.IsLocal() {
		return "", errors.Errorf("repository %q is in local-directory mode (dir %q): it has no snapshots directory", r.ID, r.localDir)
	}
	cacheDir, err := r.repoCacheDir()
	if err != nil {
		return "", err
	}
	commitHash, err := r.readCommitHashForRevision()
	if err != nil {
		return "", err
	}
	snapshotsDir := path.Join(cacheDir, "snapshots", commitHash)
	if err = os.MkdirAll(snapshotsDir, DefaultDirCreationPerm); err != nil {
		return "", errors.Wrapf(err, "while creating snapshots directory %q", snapshotsDir)
	}
	return snapshotsDir, nil
}

// String implements fmt.Stringer.
func (r *Repo) String() string {
	p := r.effectiveProvider()
	s := p.specPrefix() + r.ID
	if r.revision != "" && r.revision != p.defaultRevision() {
		s += "@" + r.revision
	}
	if r.variant != "" {
		s += ":" + r.variant
	}
	return s
}

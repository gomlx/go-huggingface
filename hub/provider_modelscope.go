package hub

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/url"
	"os"
	"path"
	"strings"
	"time"

	"github.com/gomlx/go-huggingface/internal/downloader"
	"github.com/gomlx/go-huggingface/internal/files"
	"github.com/pkg/errors"
)

type modelScopeProvider struct {
	china bool
}

func (p modelScopeProvider) id() Provider {
	if p.china {
		return ProviderModelScopeCN
	}
	return ProviderModelScope
}

func (p modelScopeProvider) displayName() string {
	if p.china {
		return "ModelScope (CN)"
	}
	return "ModelScope"
}

func (p modelScopeProvider) specPrefix() string {
	if p.china {
		return "ms-cn://"
	}
	return "ms://"
}

func (p modelScopeProvider) authErrorHint() string {
	return "ModelScope API suggests either an invalid token or a non-existent/private repository -- check that the model name is correct, or MODELSCOPE_API_TOKEN"
}

func normalizeEndpointURL(ep string) string {
	ep = strings.TrimSpace(ep)
	if ep == "" {
		return ""
	}
	if !strings.HasPrefix(ep, "http://") && !strings.HasPrefix(ep, "https://") {
		ep = "https://" + ep
	}
	return strings.TrimSuffix(ep, "/")
}

func (p modelScopeProvider) defaultEndpoint() string {
	if p.china {
		if ep := normalizeEndpointURL(os.Getenv("MODELSCOPE_CN_ENDPOINT")); ep != "" {
			return ep
		}
		return DefaultModelScopeCNEndpoint
	}
	if ep := normalizeEndpointURL(os.Getenv("MODELSCOPE_ENDPOINT")); ep != "" {
		return ep
	}
	if ep := normalizeEndpointURL(os.Getenv("MODELSCOPE_DOMAIN")); ep != "" {
		return ep
	}
	return DefaultModelScopeEndpoint
}

func (modelScopeProvider) defaultRevision() string {
	return "master"
}

func (modelScopeProvider) defaultAuthToken() string {
	if tok := os.Getenv("MODELSCOPE_API_TOKEN"); tok != "" {
		return tok
	}
	return os.Getenv("MODELSCOPE_SDK_TOKEN")
}

func (p modelScopeProvider) defaultCacheDir() string {
	if p.china {
		return DefaultModelScopeCNCacheDir()
	}
	return DefaultModelScopeCacheDir()
}

// ModelScope JSON response structures.

type msEnvelope struct {
	Code    int             `json:"Code"`
	Message string          `json:"Message"`
	Success *bool           `json:"Success"`
	Data    json.RawMessage `json:"Data"`
	// Dataset /repo/tree places pagination fields both at top-level and inside Data.
	TotalCount *int `json:"TotalCount"`
}

type msFileEntry struct {
	Name     string `json:"Name"`
	Path     string `json:"Path"`
	Type     string `json:"Type"` // "blob" or "tree"
	Size     int64  `json:"Size"`
	IsLFS    bool   `json:"IsLFS"`
	Sha256   string `json:"Sha256"`
	Revision string `json:"Revision"`
}

type msLatestCommitter struct {
	Id      string `json:"Id"`
	ShortId string `json:"ShortId"`
}

type msFilesData struct {
	Files           []msFileEntry      `json:"Files"`
	LatestCommitter *msLatestCommitter `json:"LatestCommitter"`
	TotalCount      int                `json:"TotalCount"`
}

type msRevisionEntry struct {
	Revision string `json:"Revision"`
	Sha      string `json:"Sha"`
}

type msRevisionsData struct {
	RevisionMap struct {
		Branches []msRevisionEntry `json:"Branches"`
		Tags     []msRevisionEntry `json:"Tags"`
	} `json:"RevisionMap"`
}

type msModelInfoData struct {
	Id              int64    `json:"Id"`
	Name            string   `json:"Name"`
	Path            string   `json:"Path"`
	Revision        string   `json:"Revision"`
	Downloads       int64    `json:"Downloads"`
	Stars           int64    `json:"Stars"`
	StorageSize     int64    `json:"StorageSize"`
	CreatedTime     int64    `json:"CreatedTime"`
	LastUpdatedTime int64    `json:"LastUpdatedTime"`
	License         string   `json:"License"`
	LicenseLink     string   `json:"LicenseLink"`
	Libraries       []string `json:"Libraries"`
	Tags            []string `json:"Tags"`
	ModelType       []string `json:"ModelType"`
	Architectures   []string `json:"Architectures"`
	BaseModel       []string `json:"BaseModel"`
	Visibility      int      `json:"Visibility"` // 1=private, 5=public
	IsOnline        int      `json:"IsOnline"`
}

type msDatasetInfoData struct {
	Id              int64  `json:"Id"`
	Name            string `json:"Name"`
	Namespace       string `json:"Namespace"`
	Owner           string `json:"Owner"`
	Downloads       int64  `json:"Downloads"`
	Likes           int64  `json:"Likes"`
	CreatedTime     int64  `json:"CreatedTime"`
	LastUpdatedTime int64  `json:"LastUpdatedTime"`
	Visibility      int    `json:"Visibility"`
}

func msFetchEnvelope(ctx context.Context, dm *downloader.Manager, endpointURL string) (*msEnvelope, error) {
	body, err := dm.FetchBytes(ctx, endpointURL)
	if err != nil {
		return nil, err
	}
	var env msEnvelope
	if err := json.Unmarshal(body, &env); err != nil {
		return nil, errors.Wrapf(err, "failed to parse ModelScope JSON response from %q", endpointURL)
	}
	if env.Code != 200 || (env.Success != nil && !*env.Success) {
		msg := env.Message
		if msg == "" {
			msg = fmt.Sprintf("ModelScope API error code %d", env.Code)
		}
		return nil, errors.Errorf("ModelScope API error from %q (code=%d): %s", endpointURL, env.Code, msg)
	}
	return &env, nil
}

func msUnixTime(ts int64) time.Time {
	if ts <= 0 {
		return time.Time{}
	}
	return time.Unix(ts, 0).UTC()
}

func msSiblingsFromFiles(msFiles []msFileEntry) []*FileInfo {
	siblings := make([]*FileInfo, 0, len(msFiles))
	for _, f := range msFiles {
		if f.Type != "" && f.Type != "blob" {
			// Skip "tree" directory entries.
			continue
		}
		filePath := f.Path
		if filePath == "" {
			filePath = f.Name
		}
		if filePath == "" {
			continue
		}
		fi := &FileInfo{
			Name:   filePath,
			Size:   f.Size,
			BlobID: f.Sha256,
		}
		if f.IsLFS {
			fi.LFS = &LFSInfo{
				SHA256: f.Sha256,
				Size:   f.Size,
			}
		}
		siblings = append(siblings, fi)
	}
	return siblings
}

func (p modelScopeProvider) fetchRevisionCommitHash(ctx context.Context, dm *downloader.Manager, revisionsURL, revision string) string {
	env, err := msFetchEnvelope(ctx, dm, revisionsURL)
	if err != nil {
		return ""
	}
	var revData msRevisionsData
	if err := json.Unmarshal(env.Data, &revData); err != nil {
		return ""
	}
	for _, b := range revData.RevisionMap.Branches {
		if b.Revision == revision && b.Sha != "" {
			return b.Sha
		}
	}
	for _, t := range revData.RevisionMap.Tags {
		if t.Revision == revision && t.Sha != "" {
			return t.Sha
		}
	}
	return ""
}

func (p modelScopeProvider) fetchModelRepoInfo(ctx context.Context, r *Repo) (*RepoInfo, error) {
	dm := r.GetDownloadManager()

	// 1. Fetch file tree (required).
	filesURL := fmt.Sprintf("%s/api/v1/models/%s/repo/files?Revision=%s&Recursive=true",
		r.endpoint, r.ID, url.QueryEscape(r.revision))
	filesEnv, err := msFetchEnvelope(ctx, dm, filesURL)
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to list ModelScope files for %q", r.ID)
	}
	var filesData msFilesData
	if err := json.Unmarshal(filesEnv.Data, &filesData); err != nil {
		return nil, errors.Wrapf(err, "failed to parse ModelScope files list from %q", filesURL)
	}

	// 2. Resolve commit hash for revision.
	commitHash := ""
	if isCommitHash(r.revision) {
		commitHash = r.revision
	} else {
		revisionsURL := fmt.Sprintf("%s/api/v1/models/%s/revisions", r.endpoint, r.ID)
		commitHash = p.fetchRevisionCommitHash(ctx, dm, revisionsURL, r.revision)
	}
	if commitHash == "" && filesData.LatestCommitter != nil {
		if filesData.LatestCommitter.Id != "" {
			commitHash = filesData.LatestCommitter.Id
		} else if filesData.LatestCommitter.ShortId != "" {
			commitHash = filesData.LatestCommitter.ShortId
		}
	}
	if commitHash == "" {
		commitHash = r.revision
	}

	info := &RepoInfo{
		ID:         r.ID,
		ModelID:    r.ID,
		CommitHash: commitHash,
		Siblings:   msSiblingsFromFiles(filesData.Files),
	}

	// 3. Fetch model metadata (best-effort; do not fail if only metadata has issues).
	modelURL := fmt.Sprintf("%s/api/v1/models/%s", r.endpoint, r.ID)
	if metaEnv, err := msFetchEnvelope(ctx, dm, modelURL); err == nil {
		var meta msModelInfoData
		if err := json.Unmarshal(metaEnv.Data, &meta); err == nil {
			if meta.Id != 0 {
				info.InternalID = fmt.Sprintf("%d", meta.Id)
			}
			info.Author = meta.Path
			info.Downloads = meta.Downloads
			info.Likes = meta.Stars
			info.UsedStorage = meta.StorageSize
			info.CreatedAt = msUnixTime(meta.CreatedTime)
			info.LastModified = msUnixTime(meta.LastUpdatedTime)
			info.Private = meta.Visibility == 1
			info.Disabled = meta.IsOnline == 0 && meta.Id != 0
			if len(meta.Libraries) > 0 {
				info.LibraryName = meta.Libraries[0]
			}
			tags := make([]string, 0, len(meta.Tags)+len(meta.Libraries)+len(meta.ModelType))
			seen := make(map[string]bool)
			for _, list := range [][]string{meta.Tags, meta.Libraries, meta.ModelType} {
				for _, t := range list {
					if t != "" && !seen[t] {
						seen[t] = true
						tags = append(tags, t)
					}
				}
			}
			info.Tags = tags
			if len(meta.Architectures) > 0 || len(meta.ModelType) > 0 {
				cfg := &RepoConfig{
					Architectures: meta.Architectures,
				}
				if len(meta.ModelType) > 0 {
					cfg.ModelType = meta.ModelType[0]
				}
				info.Config = cfg
			}
			if meta.License != "" || meta.LicenseLink != "" || len(meta.BaseModel) > 0 {
				card := &CardData{
					LibraryName: info.LibraryName,
					LicenseLink: meta.LicenseLink,
				}
				if meta.License != "" {
					card.License = []string{meta.License}
				}
				if len(meta.BaseModel) == 1 {
					card.BaseModel = meta.BaseModel[0]
				} else if len(meta.BaseModel) > 1 {
					card.BaseModel = meta.BaseModel
				}
				info.CardData = card
			}
		}
	}

	return info, nil
}

func (p modelScopeProvider) fetchDatasetRepoInfo(ctx context.Context, r *Repo) (*RepoInfo, error) {
	dm := r.GetDownloadManager()

	// 1. Fetch paginated file tree via /api/v1/datasets/{id}/repo/tree.
	const pageSize = 100
	var allFiles []msFileEntry
	var latestCommitter *msLatestCommitter
	totalCount := -1
	seen := 0

	for page := 1; ; page++ {
		treeURL := fmt.Sprintf("%s/api/v1/datasets/%s/repo/tree?Revision=%s&Recursive=true&PageSize=%d&PageNumber=%d",
			r.endpoint, r.ID, url.QueryEscape(r.revision), pageSize, page)
		treeEnv, err := msFetchEnvelope(ctx, dm, treeURL)
		if err != nil {
			return nil, errors.WithMessagef(err, "failed to list ModelScope dataset files for %q", r.ID)
		}
		var pageData msFilesData
		if err := json.Unmarshal(treeEnv.Data, &pageData); err != nil {
			return nil, errors.Wrapf(err, "failed to parse ModelScope dataset file tree from %q", treeURL)
		}
		if latestCommitter == nil && pageData.LatestCommitter != nil {
			latestCommitter = pageData.LatestCommitter
		}
		if totalCount < 0 {
			if pageData.TotalCount > 0 {
				totalCount = pageData.TotalCount
			} else if treeEnv.TotalCount != nil && *treeEnv.TotalCount > 0 {
				totalCount = *treeEnv.TotalCount
			}
		}
		allFiles = append(allFiles, pageData.Files...)
		seen += len(pageData.Files)
		if len(pageData.Files) == 0 || totalCount <= 0 || seen >= totalCount {
			break
		}
	}

	// 2. Resolve commit hash.
	commitHash := ""
	if isCommitHash(r.revision) {
		commitHash = r.revision
	} else {
		revisionsURL := fmt.Sprintf("%s/api/v1/datasets/%s/revisions", r.endpoint, r.ID)
		commitHash = p.fetchRevisionCommitHash(ctx, dm, revisionsURL, r.revision)
	}
	if commitHash == "" && latestCommitter != nil {
		if latestCommitter.Id != "" {
			commitHash = latestCommitter.Id
		} else if latestCommitter.ShortId != "" {
			commitHash = latestCommitter.ShortId
		}
	}
	if commitHash == "" {
		commitHash = r.revision
	}

	info := &RepoInfo{
		ID:         r.ID,
		ModelID:    r.ID,
		CommitHash: commitHash,
		Siblings:   msSiblingsFromFiles(allFiles),
	}

	// 3. Fetch dataset metadata (best-effort).
	dsURL := fmt.Sprintf("%s/api/v1/datasets/%s", r.endpoint, r.ID)
	if metaEnv, err := msFetchEnvelope(ctx, dm, dsURL); err == nil {
		var meta msDatasetInfoData
		if err := json.Unmarshal(metaEnv.Data, &meta); err == nil {
			if meta.Id != 0 {
				info.InternalID = fmt.Sprintf("%d", meta.Id)
			}
			if meta.Namespace != "" {
				info.Author = meta.Namespace
			} else {
				info.Author = meta.Owner
			}
			info.Downloads = meta.Downloads
			info.Likes = meta.Likes
			info.CreatedAt = msUnixTime(meta.CreatedTime)
			info.LastModified = msUnixTime(meta.LastUpdatedTime)
			info.Private = meta.Visibility == 1
		}
	}

	return info, nil
}

func (p modelScopeProvider) fetchRepoInfo(ctx context.Context, r *Repo, infoFilePath string, forceDownload bool) (*RepoInfo, error) {
	if files.Exists(infoFilePath) && !forceDownload {
		return readCachedRepoInfo(infoFilePath, r.endpoint)
	}

	if err := os.MkdirAll(path.Dir(infoFilePath), DefaultDirCreationPerm); err != nil {
		return nil, errors.Wrapf(err, "while creating info directory %q", path.Dir(infoFilePath))
	}

	lockPath := infoFilePath + ".lock"
	var result *RepoInfo
	var mainErr error
	errLock := files.ExecOnFileLock(lockPath, func() {
		defer func() {
			if err := os.Remove(lockPath); err != nil && !os.IsNotExist(err) {
				log.Printf("Warning: error removing lock file %q: %+v", lockPath, err)
			}
		}()

		if files.Exists(infoFilePath) && !forceDownload {
			result, mainErr = readCachedRepoInfo(infoFilePath, r.endpoint)
			return
		}

		var info *RepoInfo
		var err error
		switch r.repoType {
		case RepoTypeModel:
			info, err = p.fetchModelRepoInfo(ctx, r)
		case RepoTypeDataset:
			info, err = p.fetchDatasetRepoInfo(ctx, r)
		default:
			err = errors.Errorf("repository type %q is not supported on ModelScope", r.repoType)
		}
		if err != nil {
			mainErr = err
			return
		}

		encoded, err := json.MarshalIndent(info, "", "  ")
		if err != nil {
			mainErr = errors.Wrapf(err, "failed to serialize ModelScope repository info for %q", r.ID)
			return
		}
		partPath := infoFilePath + "." + downloader.Part
		if err := os.WriteFile(partPath, encoded, DefaultFileCreationPerm); err != nil {
			mainErr = errors.Wrapf(err, "failed to write ModelScope repository info to %q", partPath)
			return
		}
		if err := os.Rename(partPath, infoFilePath); err != nil {
			_ = os.Remove(partPath)
			mainErr = errors.Wrapf(err, "failed to move %q to %q", partPath, infoFilePath)
			return
		}
		result = info
	})
	if mainErr != nil {
		return nil, mainErr
	}
	if errLock != nil {
		return nil, errors.WithMessagef(errLock, "while locking %q to fetch ModelScope repo info", lockPath)
	}
	return result, nil
}

func readCachedRepoInfo(infoFilePath, source string) (*RepoInfo, error) {
	infoJSON, err := os.ReadFile(infoFilePath)
	if err != nil {
		return nil, errors.Wrapf(err, "failed to read info for model from disk in %q -- remove the file if you want to have it re-downloaded",
			infoFilePath)
	}
	decoder := json.NewDecoder(bytes.NewReader(infoJSON))
	newInfo := &RepoInfo{}
	if err = decoder.Decode(newInfo); err != nil {
		return nil, errors.Wrapf(err, "failed to parse info for model in %q (downloaded from %q)",
			infoFilePath, source)
	}
	return newInfo, nil
}

func escapePathSegments(filePath string) string {
	parts := strings.Split(filePath, "/")
	for i, part := range parts {
		parts[i] = url.PathEscape(part)
	}
	return strings.Join(parts, "/")
}

func (modelScopeProvider) fileURL(r *Repo, commitHash, fileName string) string {
	escaped := escapePathSegments(fileName)
	if r.repoType == RepoTypeModel {
		return fmt.Sprintf("%s/%s/resolve/%s/%s", r.endpoint, r.ID, commitHash, escaped)
	}
	return fmt.Sprintf("%s/%s/%s/resolve/%s/%s", r.endpoint, r.repoType, r.ID, commitHash, escaped)
}

func (modelScopeProvider) resolveFileMetadata(ctx context.Context, r *Repo, fileURL, fileName string) (etag string, size int64, err error) {
	// ModelScope's /repo/files and /repo/tree APIs already include the SHA-256 digest and byte size
	// for every file (both LFS and non-LFS). Use them directly when available to avoid extra HEAD
	// round-trips and inconsistent HEAD headers across ModelScope model/dataset endpoints.
	if r.info != nil {
		for _, si := range r.info.Siblings {
			if si.Name == fileName {
				sha := si.BlobID
				if sha == "" && si.LFS != nil {
					sha = si.LFS.SHA256
				}
				sz := si.Size
				if sz == 0 && si.LFS != nil {
					sz = si.LFS.Size
				}
				if sha != "" {
					return sha, sz, nil
				}
				break
			}
		}
	}

	// Fallback to HEAD (for example, when downloading by exact commit hash without RepoInfo loaded,
	// or to surface a 404 for a file not present in RepoInfo.Siblings).
	header, contentLength, err := r.GetDownloadManager().FetchHeader(ctx, fileURL)
	if err != nil {
		return "", 0, err
	}
	metadata := extractFileMetadata(header, fileURL, contentLength)
	if metadata.ETag == "" {
		return "", 0, errors.Errorf("resource %q for %q doesn't have an ETag, not able to ensure reproduceability",
			fileName, r.ID)
	}
	return metadata.ETag, metadata.Size, nil
}

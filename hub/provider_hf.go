package hub

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/gomlx/go-huggingface/internal/files"
	"github.com/pkg/errors"
)

type huggingFaceProvider struct{}

func (huggingFaceProvider) id() Provider {
	return ProviderHuggingFace
}

func (huggingFaceProvider) displayName() string {
	return "Hugging Face"
}

func (huggingFaceProvider) specPrefix() string {
	return ""
}

func (huggingFaceProvider) authErrorHint() string {
	return "Hugging Face API suggests either an invalid username/password or a non-existent/private repository -- check that the model name is correct, or HF_TOKEN"
}

func (huggingFaceProvider) defaultEndpoint() string {
	ep := os.Getenv("HF_ENDPOINT")
	if ep == "" {
		return DefaultHuggingFaceEndpoint
	}
	return strings.TrimSuffix(ep, "/")
}

func (huggingFaceProvider) defaultRevision() string {
	return "main"
}

func (huggingFaceProvider) defaultAuthToken() string {
	return os.Getenv("HF_TOKEN")
}

func (huggingFaceProvider) defaultCacheDir() string {
	return DefaultCacheDir()
}

func (huggingFaceProvider) infoURL(r *Repo) string {
	var blobs string
	if r.extraBlobsInfo {
		blobs = "?blobs=true"
	}
	return fmt.Sprintf("%s/api/%s/%s/revision/%s%s", r.endpoint, r.repoType, r.ID, r.revision, blobs)
}

func (p huggingFaceProvider) fetchRepoInfo(ctx context.Context, r *Repo, infoFilePath string, forceDownload bool) (*RepoInfo, error) {
	infoURL := p.infoURL(r)
	if !files.Exists(infoFilePath) || forceDownload {
		err := r.GetDownloadManager().LockedDownload(ctx, infoURL, infoFilePath, forceDownload, nil)
		if err != nil {
			return nil, errors.WithMessagef(err, "failed to download repository info")
		}
	}

	infoJSON, err := os.ReadFile(infoFilePath)
	if err != nil {
		return nil, errors.Wrapf(err, "failed to read info for model from disk in %q -- remove the file if you want to have it re-downloaded",
			infoFilePath)
	}

	decoder := json.NewDecoder(bytes.NewReader(infoJSON))
	newInfo := &RepoInfo{}
	if err = decoder.Decode(newInfo); err != nil {
		return nil, errors.Wrapf(err, "failed to parse info for model in %q (downloaded from %q)",
			infoFilePath, infoURL)
	}
	return newInfo, nil
}

func (huggingFaceProvider) fileURL(r *Repo, commitHash, fileName string) string {
	if r.repoType == RepoTypeModel {
		return fmt.Sprintf("%s/%s/resolve/%s/%s", r.endpoint, r.ID, commitHash, fileName)
	}
	return fmt.Sprintf("%s/%s/%s/resolve/%s/%s", r.endpoint, r.repoType, r.ID, commitHash, fileName)
}

func (huggingFaceProvider) resolveFileMetadata(ctx context.Context, r *Repo, fileURL, fileName string) (etag string, size int64, err error) {
	header, contentLength, err := r.GetDownloadManager().FetchHeader(ctx, fileURL)
	if err != nil {
		return "", 0, err
	}
	metadata := extractFileMetadata(header, fileURL, contentLength)
	if metadata.ETag == "" {
		return "", 0, errors.Errorf("resource %q for %q doesn't have an ETag, not able to ensure reproduceability",
			fileName, r.ID)
	}
	if metadata.Location != fileURL {
		// In the case of a redirect, remove authorization header when downloading blob.
		return "", 0, errors.Errorf("resource %q for %q has a redirect from %q to %q: this can be unsafe if we send our authorization token to the new URL",
			fileName, r.ID, fileURL, metadata.Location)
	}
	return metadata.ETag, metadata.Size, nil
}

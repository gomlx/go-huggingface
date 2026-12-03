package hub

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestReadCommitHashForRevision_ExactHash(t *testing.T) {
	exactHash := "c1899de289a04d12100db370d81485cdf75e47ca"
	repo := New("Qwen/Qwen3-0.6B").
		WithRevision(exactHash).
		WithEndpoint("http://invalid.unreachable.endpoint")

	hash, err := repo.readCommitHashForRevision()
	require.NoError(t, err)
	assert.Equal(t, exactHash, hash)
}

func TestReadCommitHashForRevision_CachedInfoWithoutNetwork(t *testing.T) {
	// Create a temporary cache directory with cached info for Qwen/Qwen3-0.6B revision "main".
	tempCacheDir, err := os.MkdirTemp("", "hf_cache_test")
	require.NoError(t, err)
	defer os.RemoveAll(tempCacheDir)

	repo := New("Qwen/Qwen3-0.6B").
		WithCacheDir(tempCacheDir).
		WithEndpoint("http://invalid.unreachable.endpoint")

	cacheDir, err := repo.repoCacheDir()
	require.NoError(t, err)

	infoDir := filepath.Join(cacheDir, "info")
	require.NoError(t, os.MkdirAll(infoDir, 0755))

	fixtureData, err := os.ReadFile("repo_test.json")
	require.NoError(t, err)

	infoFile := filepath.Join(infoDir, "main")
	require.NoError(t, os.WriteFile(infoFile, fixtureData, 0644))

	// readCommitHashForRevision should read from cache without issuing network requests.
	hash, err := repo.readCommitHashForRevision()
	require.NoError(t, err)
	assert.Equal(t, "c1899de289a04d12100db370d81485cdf75e47ca", hash)

	// repo.Info() should also be populated from the cached file.
	assert.NotNil(t, repo.info)
	assert.Equal(t, "c1899de289a04d12100db370d81485cdf75e47ca", repo.Info().CommitHash)
}

func TestDownloadInfo_ForceDownload_FailurePreservesCache(t *testing.T) {
	tempCacheDir, err := os.MkdirTemp("", "hf_cache_test")
	require.NoError(t, err)
	defer os.RemoveAll(tempCacheDir)

	repo := New("Qwen/Qwen3-0.6B").
		WithCacheDir(tempCacheDir).
		WithEndpoint("http://invalid.unreachable.endpoint")

	cacheDir, err := repo.repoCacheDir()
	require.NoError(t, err)

	infoDir := filepath.Join(cacheDir, "info")
	require.NoError(t, os.MkdirAll(infoDir, 0755))

	fixtureData, err := os.ReadFile("repo_test.json")
	require.NoError(t, err)

	infoFile := filepath.Join(infoDir, "main")
	require.NoError(t, os.WriteFile(infoFile, fixtureData, 0644))

	// Attempting a force-download with an invalid endpoint should fail, but must NOT delete the cached file.
	err = repo.DownloadInfo(true)
	assert.Error(t, err)

	assert.FileExists(t, infoFile)
	cachedData, err := os.ReadFile(infoFile)
	require.NoError(t, err)
	assert.Equal(t, string(fixtureData), string(cachedData))
}

func TestParseRepoSpec(t *testing.T) {
	tests := []struct {
		spec        string
		wantID      string
		wantRev     string
		wantVariant string
	}{
		{
			spec:   "Qwen/Qwen3.5-4B",
			wantID: "Qwen/Qwen3.5-4B",
		},
		{
			spec:        "unsloth/Qwen3.5-4B-GGUF:Q4_K_M",
			wantID:      "unsloth/Qwen3.5-4B-GGUF",
			wantVariant: "Q4_K_M",
		},
		{
			spec:        "unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL",
			wantID:      "unsloth/Qwen3.5-4B-GGUF",
			wantVariant: "UD-Q4_K_XL",
		},
		{
			spec:    "Qwen/Qwen3.5-4B@c1899de289a04d12100db370d81485cdf75e47ca",
			wantID:  "Qwen/Qwen3.5-4B",
			wantRev: "c1899de289a04d12100db370d81485cdf75e47ca",
		},
		{
			spec:        "unsloth/Qwen3.5-4B-GGUF@v1.0:Q4_K_M/model-00001-of-00002.gguf",
			wantID:      "unsloth/Qwen3.5-4B-GGUF",
			wantRev:     "v1.0",
			wantVariant: "Q4_K_M/model-00001-of-00002.gguf",
		},
		{
			spec:        "owner/repo@:Q8_0",
			wantID:      "owner/repo",
			wantRev:     "",
			wantVariant: "Q8_0",
		},
		{
			spec:        "owner/repo:",
			wantID:      "owner/repo",
			wantRev:     "",
			wantVariant: "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.spec, func(t *testing.T) {
			id, rev, variant := ParseRepoSpec(tc.spec)
			assert.Equal(t, tc.wantID, id)
			assert.Equal(t, tc.wantRev, rev)
			assert.Equal(t, tc.wantVariant, variant)
		})
	}
}

func TestNewWithRevisionAndVariant(t *testing.T) {
	exactHash := "c1899de289a04d12100db370d81485cdf75e47ca"
	repo := New("unsloth/Qwen3.5-4B-GGUF@" + exactHash + ":Q4_K_M").
		WithEndpoint("http://invalid.unreachable.endpoint")

	assert.Equal(t, "unsloth/Qwen3.5-4B-GGUF", repo.ID)
	assert.Equal(t, exactHash, repo.Revision())
	assert.Equal(t, "Q4_K_M", repo.Variant())
	assert.Equal(t, "unsloth/Qwen3.5-4B-GGUF@"+exactHash+":Q4_K_M", repo.String())

	// Commit-hash revision parsed from @<hash> should short-circuit without network.
	hash, err := repo.readCommitHashForRevision()
	require.NoError(t, err)
	assert.Equal(t, exactHash, hash)

	// Default revision stays "main" and is omitted from String().
	repoDefault := New("unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL")
	assert.Equal(t, "unsloth/Qwen3.5-4B-GGUF", repoDefault.ID)
	assert.Equal(t, "main", repoDefault.Revision())
	assert.Equal(t, "UD-Q4_K_XL", repoDefault.Variant())
	assert.Equal(t, "unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL", repoDefault.String())

	// Explicit WithVariant / WithRevision override inline values.
	repoDefault.WithRevision("dev").WithVariant("Q8_0")
	assert.Equal(t, "dev", repoDefault.Revision())
	assert.Equal(t, "Q8_0", repoDefault.Variant())
	assert.Equal(t, "unsloth/Qwen3.5-4B-GGUF@dev:Q8_0", repoDefault.String())
}

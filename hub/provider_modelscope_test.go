package hub

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseRepoSpecWithProvider(t *testing.T) {
	tests := []struct {
		spec         string
		wantProvider Provider
		wantID       string
		wantRev      string
		wantVariant  string
	}{
		{
			spec:         "Qwen/Qwen3-0.6B",
			wantProvider: ProviderHuggingFace,
			wantID:       "Qwen/Qwen3-0.6B",
		},
		{
			spec:         "hf://Qwen/Qwen3-0.6B",
			wantProvider: ProviderHuggingFace,
			wantID:       "Qwen/Qwen3-0.6B",
		},
		{
			spec:         "huggingface://unsloth/Qwen3.5-4B-GGUF@main:Q4_K_M",
			wantProvider: ProviderHuggingFace,
			wantID:       "unsloth/Qwen3.5-4B-GGUF",
			wantRev:      "main",
			wantVariant:  "Q4_K_M",
		},
		{
			spec:         "ms://Qwen/Qwen3-0.6B",
			wantProvider: ProviderModelScope,
			wantID:       "Qwen/Qwen3-0.6B",
		},
		{
			spec:         "modelscope://Qwen/Qwen3-0.6B@v1.0:Q8_0",
			wantProvider: ProviderModelScope,
			wantID:       "Qwen/Qwen3-0.6B",
			wantRev:      "v1.0",
			wantVariant:  "Q8_0",
		},
		{
			spec:         "MS://unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL",
			wantProvider: ProviderModelScope,
			wantID:       "unsloth/Qwen3.5-4B-GGUF",
			wantVariant:  "UD-Q4_K_XL",
		},
		{
			spec:         "ms-cn://Qwen/Qwen3-0.6B",
			wantProvider: ProviderModelScopeCN,
			wantID:       "Qwen/Qwen3-0.6B",
		},
		{
			spec:         "modelscope-cn://unsloth/Qwen3.5-4B-GGUF@master:Q4_K_M",
			wantProvider: ProviderModelScopeCN,
			wantID:       "unsloth/Qwen3.5-4B-GGUF",
			wantRev:      "master",
			wantVariant:  "Q4_K_M",
		},
		{
			spec:         "MS-CN://Qwen/Qwen3-0.6B@09b42cad3d112e832108974449ccb5e8e0f5b5d1",
			wantProvider: ProviderModelScopeCN,
			wantID:       "Qwen/Qwen3-0.6B",
			wantRev:      "09b42cad3d112e832108974449ccb5e8e0f5b5d1",
		},
		{
			// Unknown scheme is not stripped, preserving spec as-is under default provider.
			spec:         "unknown://owner/repo",
			wantProvider: ProviderHuggingFace,
			wantID:       "unknown",
			wantVariant:  "//owner/repo",
		},
	}

	for _, tc := range tests {
		t.Run(tc.spec, func(t *testing.T) {
			prov, id, rev, variant := ParseRepoSpecWithProvider(tc.spec)
			assert.Equal(t, tc.wantProvider, prov)
			assert.Equal(t, tc.wantID, id)
			assert.Equal(t, tc.wantRev, rev)
			assert.Equal(t, tc.wantVariant, variant)

			// ParseRepoSpec stays consistent with ParseRepoSpecWithProvider.
			id2, rev2, variant2 := ParseRepoSpec(tc.spec)
			assert.Equal(t, id, id2)
			assert.Equal(t, rev, rev2)
			assert.Equal(t, variant, variant2)
		})
	}
}

func TestModelScopeRepoDefaultsAndEnvIsolation(t *testing.T) {
	t.Setenv("HF_TOKEN", "hf_secret_should_not_leak")
	t.Setenv("HF_ENDPOINT", "https://custom-hf.example.com")
	t.Setenv("MODELSCOPE_API_TOKEN", "ms_secret_token")
	t.Setenv("MODELSCOPE_ENDPOINT", "")
	t.Setenv("MODELSCOPE_DOMAIN", "")
	t.Setenv("MODELSCOPE_CN_ENDPOINT", "")
	t.Setenv("MODELSCOPE_CACHE", "")
	t.Setenv("MODELSCOPE_CN_CACHE", "")
	t.Setenv("XDG_CACHE_HOME", "/tmp/test-xdg-cache")

	hfRepo := New("Qwen/Qwen3-0.6B")
	assert.Equal(t, ProviderHuggingFace, hfRepo.Provider())
	assert.Equal(t, "https://custom-hf.example.com", hfRepo.Endpoint())
	assert.Equal(t, "main", hfRepo.Revision())
	assert.Equal(t, "hf_secret_should_not_leak", hfRepo.authToken)
	assert.Equal(t, "/tmp/test-xdg-cache/huggingface/hub", hfRepo.cacheDir)
	assert.Equal(t, "Qwen/Qwen3-0.6B", hfRepo.String())

	msRepo := New("ms://Qwen/Qwen3-0.6B")
	assert.Equal(t, ProviderModelScope, msRepo.Provider())
	assert.Equal(t, DefaultModelScopeEndpoint, msRepo.Endpoint())
	assert.Equal(t, "master", msRepo.Revision())
	assert.Equal(t, "ms_secret_token", msRepo.authToken)
	assert.Equal(t, "/tmp/test-xdg-cache/modelscope/hub", msRepo.cacheDir)
	assert.Equal(t, "ms://Qwen/Qwen3-0.6B", msRepo.String())

	msCNRepo := New("ms-cn://Qwen/Qwen3-0.6B:Q4_K_M")
	assert.Equal(t, ProviderModelScopeCN, msCNRepo.Provider())
	assert.Equal(t, DefaultModelScopeCNEndpoint, msCNRepo.Endpoint())
	assert.Equal(t, "master", msCNRepo.Revision())
	assert.Equal(t, "Q4_K_M", msCNRepo.Variant())
	assert.Equal(t, "ms_secret_token", msCNRepo.authToken)
	assert.Equal(t, "/tmp/test-xdg-cache/modelscope-cn/hub", msCNRepo.cacheDir)
	assert.Equal(t, "ms-cn://Qwen/Qwen3-0.6B:Q4_K_M", msCNRepo.String())

	// Separate cache directories for HF, ModelScope (.ai), and ModelScope CN (.cn).
	assert.NotEqual(t, hfRepo.cacheDir, msRepo.cacheDir)
	assert.NotEqual(t, msRepo.cacheDir, msCNRepo.cacheDir)

	// NewModelScope and NewModelScopeCN convenience constructors.
	assert.Equal(t, ProviderModelScope, NewModelScope("Qwen/Qwen3-0.6B").Provider())
	assert.Equal(t, ProviderModelScopeCN, NewModelScope("ms-cn://Qwen/Qwen3-0.6B").Provider())
	assert.Equal(t, ProviderModelScopeCN, NewModelScopeCN("Qwen/Qwen3-0.6B").Provider())

	// Ensure HF_TOKEN is NOT inherited when MODELSCOPE_API_TOKEN is empty.
	t.Setenv("MODELSCOPE_API_TOKEN", "")
	t.Setenv("MODELSCOPE_SDK_TOKEN", "")
	msNoToken := New("ms://Qwen/Qwen3-0.6B")
	assert.Empty(t, msNoToken.authToken)

	// MODELSCOPE_DOMAIN without scheme is normalized with https://.
	t.Setenv("MODELSCOPE_DOMAIN", "modelscope.ai/")
	assert.Equal(t, "https://modelscope.ai", New("ms://Qwen/Qwen3-0.6B").Endpoint())

	// MODELSCOPE_CACHE and MODELSCOPE_CN_CACHE overrides.
	t.Setenv("MODELSCOPE_CACHE", "/data/ms-cache")
	t.Setenv("MODELSCOPE_CN_CACHE", "/data/ms-cn-cache")
	assert.Equal(t, "/data/ms-cache", New("ms://Qwen/Qwen3-0.6B").cacheDir)
	assert.Equal(t, "/data/ms-cn-cache", New("ms-cn://Qwen/Qwen3-0.6B").cacheDir)

	// WithProvider updates defaults while preserving explicitly set options.
	switched := New("Qwen/Qwen3-0.6B").
		WithCacheDir("/custom/cache").
		WithRevision("v2.0").
		WithProvider(ProviderModelScopeCN)
	assert.Equal(t, ProviderModelScopeCN, switched.Provider())
	assert.Equal(t, DefaultModelScopeCNEndpoint, switched.Endpoint())
	assert.Equal(t, "/custom/cache", switched.cacheDir)
	assert.Equal(t, "v2.0", switched.Revision())
	assert.Equal(t, "ms-cn://Qwen/Qwen3-0.6B@v2.0", switched.String())
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func TestModelScopeModelDownloadAndLFSRedirect(t *testing.T) {
	const (
		repoID    = "Qwen/Qwen3-0.6B"
		commitSHA = "c789e54ff72cea999b26ac548ee935cf33784204"
		authToken = "ms-test-secret-token"
	)

	configBytes := []byte(`{"model_type":"qwen3","hidden_size":1024}`)
	poolingBytes := []byte(`{"pooling_mode_mean_tokens":true}`)
	weightsBytes := bytes.Repeat([]byte("W"), 4096)

	var cdnSawAuth atomic.Bool
	var cdnGotAuthKey atomic.Bool
	cdnSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			cdnSawAuth.Store(true)
		}
		if r.URL.Query().Get("auth_key") == "signed-cdn-key" {
			cdnGotAuthKey.Store(true)
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("Content-Length", strconv.Itoa(len(weightsBytes)))
		w.WriteHeader(http.StatusOK)
		if r.Method != http.MethodHead {
			_, _ = w.Write(weightsBytes)
		}
	}))
	defer cdnSrv.Close()

	var headCount atomic.Int32
	var totalReqs atomic.Int32
	var apiSawAuth atomic.Bool

	msSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		totalReqs.Add(1)
		if r.Header.Get("Authorization") == "Bearer "+authToken {
			apiSawAuth.Store(true)
		}
		if r.Method == http.MethodHead {
			headCount.Add(1)
		}

		switch r.URL.Path {
		case "/api/v1/models/" + repoID + "/repo/files":
			if r.URL.Query().Get("Revision") != "master" && r.URL.Query().Get("Revision") != commitSHA {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"Code":10010205001,"Message":"revision not found","Success":false}`))
				return
			}
			resp := map[string]any{
				"Code":    200,
				"Success": true,
				"Message": "success",
				"Data": map[string]any{
					"LatestCommitter": map[string]any{
						"Id":      "",
						"ShortId": commitSHA[:8],
					},
					"Files": []map[string]any{
						// Directory entry that must be filtered out.
						{"Name": "1_Pooling", "Path": "1_Pooling", "Type": "tree", "Size": 0, "IsLFS": false},
						{"Name": "config.json", "Path": "config.json", "Type": "blob", "Size": len(configBytes), "IsLFS": false, "Sha256": sha256Hex(configBytes)},
						{"Name": "config.json", "Path": "1_Pooling/config.json", "Type": "blob", "Size": len(poolingBytes), "IsLFS": false, "Sha256": sha256Hex(poolingBytes)},
						{"Name": "model.safetensors", "Path": "model.safetensors", "Type": "blob", "Size": len(weightsBytes), "IsLFS": true, "Sha256": sha256Hex(weightsBytes)},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)

		case "/api/v1/models/" + repoID + "/revisions":
			resp := map[string]any{
				"Code":    200,
				"Success": true,
				"Data": map[string]any{
					"RevisionMap": map[string]any{
						"Branches": []map[string]any{
							{"Revision": "master", "Sha": commitSHA},
						},
						"Tags": []map[string]any{},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)

		case "/api/v1/models/" + repoID:
			resp := map[string]any{
				"Code":    200,
				"Success": true,
				"Data": map[string]any{
					"Id":              412233,
					"Name":            "Qwen3-0.6B",
					"Path":            "Qwen",
					"Downloads":       1036,
					"Stars":           42,
					"StorageSize":     1519209873,
					"CreatedTime":     1746034877,
					"LastUpdatedTime": 1764664298,
					"License":         "apache-2.0",
					"Libraries":       []string{"transformers", "safetensors"},
					"ModelType":       []string{"qwen3"},
					"BaseModel":       []string{"Qwen/Qwen3-0.6B-Base"},
					"Visibility":      5,
					"IsOnline":        1,
				},
			}
			_ = json.NewEncoder(w).Encode(resp)

		case "/" + repoID + "/resolve/" + commitSHA + "/config.json":
			w.Header().Set("X-Linked-Etag", sha256Hex(configBytes))
			w.Header().Set("Content-Length", strconv.Itoa(len(configBytes)))
			w.WriteHeader(http.StatusOK)
			if r.Method != http.MethodHead {
				_, _ = w.Write(configBytes)
			}

		case "/" + repoID + "/resolve/" + commitSHA + "/1_Pooling/config.json":
			w.Header().Set("X-Linked-Etag", sha256Hex(poolingBytes))
			w.Header().Set("Content-Length", strconv.Itoa(len(poolingBytes)))
			w.WriteHeader(http.StatusOK)
			if r.Method != http.MethodHead {
				_, _ = w.Write(poolingBytes)
			}

		case "/" + repoID + "/resolve/" + commitSHA + "/model.safetensors":
			if r.Method == http.MethodHead {
				w.Header().Set("X-Linked-Etag", sha256Hex(weightsBytes))
				w.WriteHeader(http.StatusOK)
				return
			}
			http.Redirect(w, r, cdnSrv.URL+"/prod/lfs-objects/weights?filename=model.safetensors&auth_key=signed-cdn-key", http.StatusFound)

		default:
			http.NotFound(w, r)
		}
	}))
	defer msSrv.Close()

	cacheDir := t.TempDir()
	var progressBuf bytes.Buffer
	repo := New("ms://" + repoID).
		WithEndpoint(msSrv.URL).
		WithCacheDir(cacheDir).
		WithAuth(authToken)
	repo.progressWriter = &progressBuf

	// Verify metadata & file listing (tree entry must be filtered out).
	require.NoError(t, repo.DownloadInfo(false))
	info := repo.Info()
	require.NotNil(t, info)
	assert.Equal(t, commitSHA, info.CommitHash)
	assert.Equal(t, "Qwen", info.Author)
	assert.Equal(t, int64(1036), info.Downloads)
	assert.Equal(t, int64(42), info.Likes)
	assert.Equal(t, "transformers", info.LibraryName)
	require.NotNil(t, info.CardData)
	assert.Equal(t, []string{"apache-2.0"}, info.CardData.License)
	assert.Equal(t, "Qwen/Qwen3-0.6B-Base", info.CardData.BaseModel)
	require.NotNil(t, info.Config)
	assert.Equal(t, "qwen3", info.Config.ModelType)

	var names []string
	for name, err := range repo.IterFileNames() {
		require.NoError(t, err)
		names = append(names, name)
	}
	assert.Equal(t, []string{"config.json", "1_Pooling/config.json", "model.safetensors"}, names)
	assert.True(t, repo.HasFile("1_Pooling/config.json"))
	assert.False(t, repo.HasFile("1_Pooling"))

	// Download all files (including nested non-LFS and 302-redirected LFS file).
	paths, err := repo.DownloadFiles(names...)
	require.NoError(t, err)
	require.Len(t, paths, 3)

	gotCfg, err := os.ReadFile(paths[0])
	require.NoError(t, err)
	assert.Equal(t, configBytes, gotCfg)

	gotPool, err := os.ReadFile(paths[1])
	require.NoError(t, err)
	assert.Equal(t, poolingBytes, gotPool)

	gotWeights, err := os.ReadFile(paths[2])
	require.NoError(t, err)
	assert.Equal(t, weightsBytes, gotWeights)

	// Verify auth token reached API, was NOT leaked across host redirect to CDN, and CDN query params survived.
	assert.True(t, apiSawAuth.Load())
	assert.False(t, cdnSawAuth.Load(), "Authorization header must not be forwarded to cross-host CDN redirect")
	assert.True(t, cdnGotAuthKey.Load(), "signed CDN query parameter must be preserved across redirect")

	// Verify Phase 1 skipped HEAD requests because Sha256 was already in RepoInfo.
	assert.Equal(t, int32(0), headCount.Load())

	// Progress header should say ModelScope, not Hugging Face.
	assert.Contains(t, progressBuf.String(), `ModelScope repo "Qwen/Qwen3-0.6B":`)

	// Second call when cached should make zero HTTP requests.
	totalReqs.Store(0)
	paths2, err := repo.DownloadFiles(names...)
	require.NoError(t, err)
	assert.Equal(t, paths, paths2)
	assert.Equal(t, int32(0), totalReqs.Load())

	// Missing file should fail cleanly without creating empty snapshot subdirectories.
	_, err = repo.DownloadFile("nonexistent_dir/missing.json")
	require.Error(t, err)
	snapshotDir, err := repo.repoSnapshotsDir()
	require.NoError(t, err)
	_, statErr := os.Stat(filepath.Join(snapshotDir, "nonexistent_dir"))
	assert.True(t, os.IsNotExist(statErr))

	// Exact commit hash without prior DownloadInfo falls back to HEAD (X-Linked-Etag).
	headCount.Store(0)
	exactRepo := New("ms://" + repoID + "@" + commitSHA).
		WithEndpoint(msSrv.URL).
		WithCacheDir(t.TempDir()).
		WithAuth("")
	p, err := exactRepo.DownloadFile("config.json")
	require.NoError(t, err)
	gotExact, err := os.ReadFile(p)
	require.NoError(t, err)
	assert.Equal(t, configBytes, gotExact)
	assert.Equal(t, int32(1), headCount.Load())
}

func TestModelScopeDatasetPaginationAndDownload(t *testing.T) {
	const (
		dsID    = "swift/self-cognition"
		shortID = "02e21791"
	)
	file1 := []byte("readme content")
	file2 := []byte(`{"id":1}` + "\n")
	file3 := []byte(`{"id":2}` + "\n")

	var treeCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/datasets/" + dsID + "/repo/tree":
			treeCalls.Add(1)
			page := r.URL.Query().Get("PageNumber")
			if page == "1" {
				// Return 2 entries (1 tree + 1 blob) with TotalCount=4 to exercise pagination.
				_ = json.NewEncoder(w).Encode(map[string]any{
					"Code":       200,
					"TotalCount": 4,
					"Data": map[string]any{
						"TotalCount": 4,
						"LatestCommitter": map[string]any{
							"Id":      nil,
							"ShortId": shortID,
						},
						"Files": []map[string]any{
							{"Name": "data", "Path": "data", "Type": "tree", "Size": 0},
							{"Name": "README.md", "Path": "README.md", "Type": "blob", "Size": len(file1), "IsLFS": false, "Sha256": sha256Hex(file1)},
						},
					},
				})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"Code":       200,
				"TotalCount": 4,
				"Data": map[string]any{
					"TotalCount": 4,
					"Files": []map[string]any{
						{"Name": "train-00000.parquet", "Path": "data/train-00000.parquet", "Type": "blob", "Size": len(file2), "IsLFS": true, "Sha256": sha256Hex(file2)},
						{"Name": "train-00001.parquet", "Path": "data/train-00001.parquet", "Type": "blob", "Size": len(file3), "IsLFS": true, "Sha256": sha256Hex(file3)},
					},
				},
			})

		case "/api/v1/datasets/" + dsID + "/revisions":
			// Real ModelScope dataset /revisions omits "Sha".
			_ = json.NewEncoder(w).Encode(map[string]any{
				"Code": 200,
				"Data": map[string]any{
					"RevisionMap": map[string]any{
						"Branches": []map[string]any{{"Revision": "master"}},
						"Tags":     []map[string]any{},
					},
				},
			})

		case "/api/v1/datasets/" + dsID:
			_ = json.NewEncoder(w).Encode(map[string]any{
				"Code": 200,
				"Data": map[string]any{
					"Id":        57261,
					"Namespace": "swift",
					"Downloads": 242,
					"Likes":     20,
				},
			})

		case "/datasets/" + dsID + "/resolve/" + shortID + "/README.md":
			// Note: No ETag header (matching live ModelScope dataset behavior).
			w.Header().Set("Content-Length", strconv.Itoa(len(file1)))
			_, _ = w.Write(file1)

		case "/datasets/" + dsID + "/resolve/" + shortID + "/data/train-00000.parquet":
			w.Header().Set("Content-Length", strconv.Itoa(len(file2)))
			_, _ = w.Write(file2)

		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	repo := New("ms-cn://" + dsID).
		WithType(RepoTypeDataset).
		WithEndpoint(srv.URL).
		WithCacheDir(t.TempDir()).
		WithAuth("")

	require.NoError(t, repo.DownloadInfo(false))
	assert.Equal(t, int32(2), treeCalls.Load(), "should paginate through both /repo/tree pages")
	assert.Equal(t, shortID, repo.Info().CommitHash)
	assert.Equal(t, "swift", repo.Info().Author)

	var names []string
	for name, err := range repo.IterFileNames() {
		require.NoError(t, err)
		names = append(names, name)
	}
	assert.Equal(t, []string{"README.md", "data/train-00000.parquet", "data/train-00001.parquet"}, names)

	// Download both non-LFS (without ETag on HEAD) and LFS dataset files.
	paths, err := repo.DownloadFiles("README.md", "data/train-00000.parquet")
	require.NoError(t, err)
	got1, err := os.ReadFile(paths[0])
	require.NoError(t, err)
	assert.Equal(t, file1, got1)
	got2, err := os.ReadFile(paths[1])
	require.NoError(t, err)
	assert.Equal(t, file2, got2)
}

func TestModelScopeErrorsAndCachePreservation(t *testing.T) {
	// 1. HTTP 401 should mention MODELSCOPE_API_TOKEN (not HF_TOKEN).
	srv401 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"Code":10010205002,"Message":"unauthorized access","Success":false}`))
	}))
	defer srv401.Close()

	repo401 := New("ms://private/model").
		WithEndpoint(srv401.URL).
		WithCacheDir(t.TempDir()).
		WithAuth("")
	err := repo401.DownloadInfo(false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unauthorized access")
	assert.Contains(t, err.Error(), "MODELSCOPE_API_TOKEN")
	assert.NotContains(t, err.Error(), "HF_TOKEN")

	// 2. HTTP 200 with ModelScope JSON error envelope (Code != 200) must fail.
	srvErrEnv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"Code":10010205001,"Message":"record not found","Success":false}`))
	}))
	defer srvErrEnv.Close()

	cacheDir := t.TempDir()
	repo := New("ms://org/model").
		WithEndpoint(srvErrEnv.URL).
		WithCacheDir(cacheDir).
		WithAuth("")

	// Pre-populate cached info/master and verify failed forceDownload preserves it.
	repoDir, err := repo.repoCacheDir()
	require.NoError(t, err)
	infoFile := filepath.Join(repoDir, "info", "master")
	require.NoError(t, os.MkdirAll(filepath.Dir(infoFile), 0755))
	origContent := `{"id":"org/model","sha":"1111111111111111111111111111111111111111","siblings":[]}`
	require.NoError(t, os.WriteFile(infoFile, []byte(origContent), 0644))

	err = repo.DownloadInfo(true)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "record not found")
	afterBytes, err := os.ReadFile(infoFile)
	require.NoError(t, err)
	assert.Equal(t, origContent, string(afterBytes))
}

func TestModelScopeLiveSmoke(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping live ModelScope network test in -short mode")
	}
	repo := New("ms://Qwen/Qwen3-0.6B").WithCacheDir(t.TempDir()).WithProgressBar(false)
	require.NoError(t, repo.DownloadInfo(false))
	info := repo.Info()
	require.NotNil(t, info)
	assert.NotEmpty(t, info.CommitHash)
	assert.True(t, repo.HasFile("config.json"))

	data, err := repo.ReadFile("config.json")
	require.NoError(t, err)
	assert.Contains(t, string(data), `"model_type"`)
}

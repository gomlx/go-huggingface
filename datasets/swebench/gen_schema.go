package swebench

type Record struct {
	Repo                   string `json:"repo" parquet:"repo"`
	InstanceID             string `json:"instance_id" parquet:"instance_id"`
	BaseCommit             string `json:"base_commit" parquet:"base_commit"`
	Patch                  string `json:"patch" parquet:"patch"`
	TestPatch              string `json:"test_patch" parquet:"test_patch"`
	ProblemStatement       string `json:"problem_statement" parquet:"problem_statement"`
	HintsText              string `json:"hints_text" parquet:"hints_text"`
	CreatedAt              string `json:"created_at" parquet:"created_at"`
	Version                string `json:"version" parquet:"version"`
	FAILTOPASS             string `json:"FAIL_TO_PASS" parquet:"FAIL_TO_PASS"`
	PASSTOPASS             string `json:"PASS_TO_PASS" parquet:"PASS_TO_PASS"`
	EnvironmentSetupCommit string `json:"environment_setup_commit" parquet:"environment_setup_commit"`
	Difficulty             string `json:"difficulty" parquet:"difficulty"`
}

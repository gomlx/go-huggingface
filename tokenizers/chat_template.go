package tokenizers

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/gomlx/go-huggingface/hub"
)

var (
	// ErrNoChatTemplate is returned when a repository does not provide a chat template
	// (neither chat_template.jinja nor a chat_template field in tokenizer_config.json).
	ErrNoChatTemplate = errors.New("no chat template found")

	// ErrUnsupportedChatTemplate is returned when a chat template appears to synthesize a
	// default system prompt using custom Jinja logic that cannot be reliably extracted
	// without a full Jinja2 evaluator.
	ErrUnsupportedChatTemplate = errors.New("unsupported chat template format for default system prompt extraction")
)

// DefaultSystemPromptOptions configures optional parameters when extracting a default
// system prompt from a Jinja chat template.
type DefaultSystemPromptOptions struct {
	// Date is the reference date used when a chat template interpolates the current date
	// (for example via Jinja's strftime_now('%Y-%m-%d') or strftime_now('%d %b %Y')).
	//
	// If zero, dynamic current-date lines (such as Muse Glimmer's `Current date: ...`
	// guarded by `if current_date`) are omitted, keeping extraction deterministic.
	// Callers that want to match a specific run date (such as time.Now() or a saved
	// benchmark's timestamp) can set Date explicitly.
	Date time.Time
}

// ReadChatTemplate reads the raw Jinja chat template string from a HuggingFace repository.
// It checks "chat_template.jinja" first (the modern Transformers convention) and falls back
// to the "chat_template" field in "tokenizer_config.json" (supporting both a plain string
// and a list of named templates, preferring the entry named "default").
//
// Returns ErrNoChatTemplate if no chat template is present in the repository.
func ReadChatTemplate(repo *hub.Repo) (string, error) {
	if repo == nil {
		return "", ErrNoChatTemplate
	}
	hasInfo := repo.DownloadInfo(false) == nil

	if !hasInfo || repo.HasFile("chat_template.jinja") {
		if data, err := repo.ReadFile("chat_template.jinja"); err == nil {
			if tmpl := strings.TrimSpace(string(data)); tmpl != "" {
				return string(data), nil
			}
		}
	}

	if !hasInfo || repo.HasFile("tokenizer_config.json") {
		if data, err := repo.ReadFile("tokenizer_config.json"); err == nil {
			if tmpl, ok := parseChatTemplateFromTokenizerConfig(data); ok {
				return tmpl, nil
			}
		}
	}

	return "", ErrNoChatTemplate
}

// parseChatTemplateFromTokenizerConfig extracts the chat_template field from tokenizer_config.json.
func parseChatTemplateFromTokenizerConfig(data []byte) (string, bool) {
	var raw struct {
		ChatTemplate json.RawMessage `json:"chat_template"`
	}
	if err := json.Unmarshal(data, &raw); err != nil || len(raw.ChatTemplate) == 0 || string(raw.ChatTemplate) == "null" {
		return "", false
	}

	var single string
	if err := json.Unmarshal(raw.ChatTemplate, &single); err == nil {
		if strings.TrimSpace(single) != "" {
			return single, true
		}
		return "", false
	}

	var list []struct {
		Name     string `json:"name"`
		Template string `json:"template"`
	}
	if err := json.Unmarshal(raw.ChatTemplate, &list); err == nil {
		for _, entry := range list {
			if entry.Name == "default" && strings.TrimSpace(entry.Template) != "" {
				return entry.Template, true
			}
		}
		for _, entry := range list {
			if strings.TrimSpace(entry.Template) != "" {
				return entry.Template, true
			}
		}
	}
	return "", false
}

// DefaultSystemPrompt reads the chat template from repo and performs a best-effort extraction
// of the model's default system prompt (the system message text injected when the caller
// passes no system message and no tools).
//
// Returns:
//   - ("", ErrNoChatTemplate) if the repo has no chat template.
//   - ("", nil) if the chat template does not define a default system prompt (for example,
//     when it only emits a system turn if the user explicitly supplies one).
//   - (prompt, nil) if a default system prompt was extracted.
//   - ("", ErrUnsupportedChatTemplate) if the template appears to synthesize a default system
//     prompt with custom Jinja logic that could not be safely interpreted.
func DefaultSystemPrompt(repo *hub.Repo, opts ...DefaultSystemPromptOptions) (string, error) {
	tmpl, err := ReadChatTemplate(repo)
	if err != nil {
		return "", err
	}
	return ExtractDefaultSystemPrompt(tmpl, opts...)
}

// ExtractDefaultSystemPrompt performs a best-effort extraction of the default system prompt
// from a Jinja2 chat template string (assuming no user-provided system message and no tools).
//
// Supported common HuggingFace template patterns include:
//   - Explicit default system prompt variables (e.g. `default_system_prompt = '...'`).
//   - Structured `sys = namespace(parts=[...])` builders (such as Meta Muse Glimmer 1.5).
//   - Llama 3.1/3.2/3.3 unconditional `Cutting Knowledge Date` / `Today Date` headers.
//   - Conditional `else` fallback system blocks (such as Qwen2/2.5 ChatML and Llama-2).
//   - Templates that only emit a system block when the caller provides a system message
//     (e.g. Qwen3/3.5, Gemma 2/3/4, Phi-3.5), which return ("", nil).
//
// If the template appears to construct a default system prompt using unrecognized custom
// Jinja logic, it returns ("", ErrUnsupportedChatTemplate).
func ExtractDefaultSystemPrompt(chatTemplate string, opts ...DefaultSystemPromptOptions) (string, error) {
	var opt DefaultSystemPromptOptions
	if len(opts) > 0 {
		opt = opts[0]
	}

	cleaned := stripJinjaComments(chatTemplate)
	if strings.TrimSpace(cleaned) == "" {
		return "", nil
	}

	// 1. Structured namespace parts builder (e.g. Meta Muse Glimmer 1.5).
	if strings.Contains(cleaned, "namespace(parts=") && strings.Contains(cleaned, "<|start|>system<|message|>") {
		prompt, err := extractNamespacePartsSystemPrompt(cleaned, opt.Date)
		if err != nil {
			return "", err
		}
		return prompt, nil
	}

	// 2. Explicit default system prompt variable assignment.
	if prompt, ok := extractDefaultSystemPromptVar(cleaned); ok {
		return prompt, nil
	}

	// 3. Llama 3.1 / 3.2 / 3.3 style unconditional Cutting Knowledge Date / Today Date header.
	if strings.Contains(cleaned, "Cutting Knowledge Date:") && strings.Contains(cleaned, "<|start_header_id|>system<|end_header_id|>") {
		if prompt, ok := extractLlama3SystemPrompt(cleaned, opt.Date); ok {
			return prompt, nil
		}
		return "", ErrUnsupportedChatTemplate
	}

	// Prepare a simplified body without macros and without tool-specific branches so we can
	// analyze the no-tools path accurately.
	body := stripJinjaMacros(cleaned)
	noToolsBody := stripToolsOnlyBranches(body)

	// 4. Fallback `else` branch emitting a literal system block (e.g. Qwen2 / Qwen2.5 / Llama-2).
	if prompt, ok := extractElseFallbackSystemPrompt(noToolsBody); ok {
		return prompt, nil
	}

	// 5. Verify whether the template actually has no default system prompt (all system turns
	// are guarded by user-provided system messages) vs. custom logic we don't understand.
	if hasUnconditionalSystemBlock(noToolsBody) {
		return "", ErrUnsupportedChatTemplate
	}

	return "", nil
}

// --- Pattern 1: Muse Glimmer / namespace(parts=[...]) builder ---

var (
	reSetDefaultStr = regexp.MustCompile(`\{%-?\s*set\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*[a-zA-Z_][a-zA-Z0-9_]*\s*\|\s*default\(\s*(['"])`)
	reSetStrftime   = regexp.MustCompile(`\{%-?\s*set\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=[^%]*strftime_now\(\s*(['"])([^'"]+)['"]\s*\)`)
	reSetDict       = regexp.MustCompile(`\{%-?\s*set\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*\{([^}]+)\}\s*-?%\}`)
	reSysPartsInit  = regexp.MustCompile(`\{%-?\s*set\s+sys\s*=\s*namespace\(\s*parts\s*=\s*\[(.*?)\]\s*\)\s*-?%\}`)
	reSysPartsJoin  = regexp.MustCompile(`sys\.parts\s*\|\s*join\(\s*(['"])`)
	reJinjaTag      = regexp.MustCompile(`(?s)(\{%-?.*?-?%\}|\{\{-?.*?-?\}\})`)
)

func extractNamespacePartsSystemPrompt(tmpl string, refDate time.Time) (string, error) {
	vars := make(map[string]string)
	maps := make(map[string]map[string]string)

	// Extract `set x = x | default('val', ...)` scalar defaults.
	for _, loc := range reSetDefaultStr.FindAllStringSubmatchIndex(tmpl, -1) {
		varName := tmpl[loc[2]:loc[3]]
		quoteStart := loc[4]
		if val, _, ok := parseJinjaStringLiteral(tmpl[quoteStart:]); ok {
			vars[varName] = val
		}
	}

	// Extract `strftime_now('fmt')` date variables.
	for _, m := range reSetStrftime.FindAllStringSubmatch(tmpl, -1) {
		varName := m[1]
		pyFmt := m[3]
		if !refDate.IsZero() {
			vars[varName] = formatStrftime(refDate, pyFmt)
		}
	}

	// Extract simple dictionary mappings (e.g. reasoning_effort_map = {'low': 8, ...}).
	for _, m := range reSetDict.FindAllStringSubmatch(tmpl, -1) {
		mapName := m[1]
		entries := parseSimpleJinjaDict(m[2])
		if len(entries) > 0 {
			maps[mapName] = entries
		}
	}

	// Extract initial `sys = namespace(parts=[...])`.
	initLoc := reSysPartsInit.FindStringSubmatchIndex(tmpl)
	if initLoc == nil {
		return "", ErrUnsupportedChatTemplate
	}
	initListStr := tmpl[initLoc[2]:initLoc[3]]
	initItems, ok := splitJinjaList(initListStr)
	if !ok {
		return "", ErrUnsupportedChatTemplate
	}

	var parts []string
	for _, item := range initItems {
		val, ok := evalSimpleJinjaExpr(item, vars, maps)
		if !ok {
			return "", ErrUnsupportedChatTemplate
		}
		parts = append(parts, val)
	}

	// Walk tags between `set sys = namespace(parts=...)` and the system message emission.
	afterInit := tmpl[initLoc[1]:]
	emitIdx := strings.Index(afterInit, "<|start|>system<|message|>")
	if emitIdx < 0 {
		return "", ErrUnsupportedChatTemplate
	}
	section := afterInit[:emitIdx]

	// Track enclosing `if` conditions inside the sys.parts assembly section.
	type condFrame struct {
		active bool
	}
	var stack []condFrame
	isActive := func() bool {
		for _, f := range stack {
			if !f.active {
				return false
			}
		}
		return true
	}

	for _, tag := range reJinjaTag.FindAllString(section, -1) {
		if !strings.HasPrefix(tag, "{%") {
			continue
		}
		inner := trimJinjaTag(tag)
		switch {
		case strings.HasPrefix(inner, "if "):
			cond := strings.TrimSpace(strings.TrimPrefix(inner, "if "))
			active, known := evalNamespaceCond(cond, vars)
			if !known {
				// Unknown guard inside sys.parts construction: fail conservatively.
				return "", ErrUnsupportedChatTemplate
			}
			stack = append(stack, condFrame{active: active})
		case inner == "else":
			if len(stack) > 0 {
				stack[len(stack)-1].active = !stack[len(stack)-1].active
			}
		case strings.HasPrefix(inner, "elif "):
			if len(stack) > 0 {
				if stack[len(stack)-1].active {
					stack[len(stack)-1].active = false
				} else {
					cond := strings.TrimSpace(strings.TrimPrefix(inner, "elif "))
					active, known := evalNamespaceCond(cond, vars)
					if !known {
						return "", ErrUnsupportedChatTemplate
					}
					stack[len(stack)-1].active = active
				}
			}
		case inner == "endif":
			if len(stack) > 0 {
				stack = stack[:len(stack)-1]
			}
		case strings.HasPrefix(inner, "set sys.parts"):
			if !isActive() {
				continue
			}
			// Expect `set sys.parts = sys.parts + [expr]`
			plusIdx := strings.Index(inner, "+")
			if plusIdx < 0 {
				return "", ErrUnsupportedChatTemplate
			}
			rhs := strings.TrimSpace(inner[plusIdx+1:])
			if !strings.HasPrefix(rhs, "[") || !strings.HasSuffix(rhs, "]") {
				return "", ErrUnsupportedChatTemplate
			}
			items, ok := splitJinjaList(rhs[1 : len(rhs)-1])
			if !ok {
				return "", ErrUnsupportedChatTemplate
			}
			for _, item := range items {
				trimmedItem := strings.TrimSpace(item)
				if strings.HasPrefix(trimmedItem, "render_valid_recipients(") {
					rendered, err := evalRenderValidRecipients(tmpl)
					if err != nil {
						return "", err
					}
					parts = append(parts, rendered)
					continue
				}
				val, ok := evalSimpleJinjaExpr(trimmedItem, vars, maps)
				if !ok {
					return "", ErrUnsupportedChatTemplate
				}
				parts = append(parts, val)
			}
		}
	}

	// Determine join separator from `sys.parts | join('...')`.
	sep := "\n\n"
	emitLine := afterInit[emitIdx:]
	if jLoc := reSysPartsJoin.FindStringSubmatchIndex(emitLine); jLoc != nil {
		if s, _, ok := parseJinjaStringLiteral(emitLine[jLoc[2]:]); ok {
			sep = s
		}
	}

	if len(parts) == 0 {
		return "", ErrUnsupportedChatTemplate
	}
	return strings.Join(parts, sep), nil
}

// evalNamespaceCond evaluates standard guards inside a namespace sys.parts builder
// under default inputs (no user system message, no tools, no response_format).
func evalNamespaceCond(cond string, vars map[string]string) (active bool, known bool) {
	c := strings.TrimSpace(cond)
	switch {
	case c == "current_date":
		return vars["current_date"] != "", true
	case c == "ns.instructions" || c == "tools" || strings.HasPrefix(c, "response_format"):
		return false, true
	case strings.Contains(c, "not in") && strings.Contains(c, "ns.instructions"):
		// e.g. `'reasoning strength:' not in ((ns.instructions if ns.instructions else '') | lower)`
		// Since ns.instructions is empty, `'...' not in ''` is true.
		return true, true
	default:
		return false, false
	}
}

// evalRenderValidRecipients evaluates the `render_valid_recipients(tools)` macro from
// a Muse Glimmer chat template with `tools = none`.
func evalRenderValidRecipients(tmpl string) (string, error) {
	reMacro := regexp.MustCompile(`(?s)\{%-?\s*macro\s+render_valid_recipients\([^)]*\)\s*-?%\}(.*?)\{%-?\s*endmacro\s*-?%\}`)
	m := reMacro.FindStringSubmatch(tmpl)
	if m == nil {
		return "", ErrUnsupportedChatTemplate
	}
	macroBody := stripToolsOnlyBranches(m[1])

	var recipients []string
	var out strings.Builder

	for _, tag := range reJinjaTag.FindAllString(macroBody, -1) {
		if strings.HasPrefix(tag, "{%") {
			inner := trimJinjaTag(tag)
			// Collect `set rns.recipients = rns.recipients + ['"self"']`
			if strings.Contains(inner, "rns.recipients") && strings.Contains(inner, "+") {
				plusIdx := strings.Index(inner, "+")
				rhs := strings.TrimSpace(inner[plusIdx+1:])
				if strings.HasPrefix(rhs, "[") && strings.HasSuffix(rhs, "]") {
					items, ok := splitJinjaList(rhs[1 : len(rhs)-1])
					if !ok {
						return "", ErrUnsupportedChatTemplate
					}
					for _, item := range items {
						val, ok := evalSimpleJinjaExpr(item, nil, nil)
						if !ok {
							return "", ErrUnsupportedChatTemplate
						}
						recipients = append(recipients, val)
					}
				}
			}
			continue
		}
		if strings.HasPrefix(tag, "{{") {
			inner := trimJinjaExpr(tag)
			// Handle `'\n# Valid recipients: ' ~ rns.recipients | join(', ') ~ '.'`
			if strings.Contains(inner, "rns.recipients") && strings.Contains(inner, "join(") {
				joined := strings.Join(recipients, ", ")
				// Replace `rns.recipients | join('...')` with a placeholder variable.
				reJoin := regexp.MustCompile(`rns\.recipients\s*\|\s*join\(\s*(['"])([^'"]*)['"]\s*\)`)
				if jm := reJoin.FindStringSubmatch(inner); jm != nil {
					joined = strings.Join(recipients, jm[2])
				}
				replaced := reJoin.ReplaceAllString(inner, "__recipients_joined__")
				val, ok := evalSimpleJinjaExpr(replaced, map[string]string{"__recipients_joined__": joined}, nil)
				if !ok {
					return "", ErrUnsupportedChatTemplate
				}
				out.WriteString(val)
				continue
			}
			val, ok := evalSimpleJinjaExpr(inner, nil, nil)
			if !ok {
				return "", ErrUnsupportedChatTemplate
			}
			out.WriteString(val)
		}
	}

	res := strings.TrimSpace(out.String())
	if res == "" {
		return "", ErrUnsupportedChatTemplate
	}
	return res, nil
}

// --- Pattern 2: Explicit default_system_prompt / default_system_message variable ---

var reDefaultSysVar = regexp.MustCompile(`\{%-?\s*set\s+(?:default_system_prompt|default_system_message)\s*=\s*(['"])`)

func extractDefaultSystemPromptVar(tmpl string) (string, bool) {
	loc := reDefaultSysVar.FindStringSubmatchIndex(tmpl)
	if loc == nil {
		return "", false
	}
	val, _, ok := parseJinjaStringLiteral(tmpl[loc[2]:])
	if !ok || strings.TrimSpace(val) == "" {
		return "", false
	}
	return val, true
}

// --- Pattern 3: Llama 3.1 / 3.2 / 3.3 header ---

var reLlama3DateStr = regexp.MustCompile(`strftime_now\(\s*(['"])([^'"]+)['"]\s*\)`)

func extractLlama3SystemPrompt(tmpl string, refDate time.Time) (string, bool) {
	startIdx := strings.Index(tmpl, "<|start_header_id|>system<|end_header_id|>")
	if startIdx < 0 {
		return "", false
	}
	section := tmpl[startIdx:]
	if endIdx := strings.Index(section, "<|eot_id|>"); endIdx >= 0 {
		section = section[:endIdx]
	}

	vars := map[string]string{}
	if !refDate.IsZero() {
		if m := reLlama3DateStr.FindStringSubmatch(tmpl); m != nil {
			vars["date_string"] = formatStrftime(refDate, m[2])
		}
	}

	var lines []string
	for _, tag := range reJinjaTag.FindAllString(section, -1) {
		if !strings.HasPrefix(tag, "{{") {
			continue
		}
		inner := trimJinjaExpr(tag)
		if strings.Contains(inner, "Cutting Knowledge Date:") {
			if val, ok := evalSimpleJinjaExpr(inner, vars, nil); ok {
				lines = append(lines, strings.TrimSpace(val))
			}
		} else if strings.Contains(inner, "Today Date:") {
			if vars["date_string"] != "" {
				if val, ok := evalSimpleJinjaExpr(inner, vars, nil); ok {
					lines = append(lines, strings.TrimSpace(val))
				}
			}
		}
	}
	if len(lines) == 0 {
		return "", false
	}
	return strings.Join(lines, "\n"), true
}

// --- Pattern 4: Else-fallback literal system block (Qwen2 / Qwen2.5 / ChatML / Llama-2) ---

type systemBlockDelims struct {
	open  string
	close string
}

var knownSystemBlocks = []systemBlockDelims{
	{open: "<|im_start|>system\n", close: "<|im_end|>"},
	{open: "<|start|>system<|message|>", close: "<|eot|>"},
	{open: "<|system|>\n", close: "<|end|>"},
	{open: "<|start_header_id|>system<|end_header_id|>\n\n", close: "<|eot_id|>"},
	{open: "<<SYS>>\n", close: "\n<</SYS>>"},
	{open: "<<SYS>>", close: "<</SYS>>"},
}

var reRoleSystemIf = regexp.MustCompile(`\{%-?\s*if\b[^%]*['"]system['"][^%]*-?%\}`)

func extractElseFallbackSystemPrompt(tmpl string) (string, bool) {
	// Look for `{% if ... 'system' ... %} ... {% else %} ... {% endif %}` blocks.
	for _, loc := range reRoleSystemIf.FindAllStringIndex(tmpl, -1) {
		elseBody, ok := extractMatchingElseBody(tmpl[loc[1]:])
		if !ok {
			continue
		}
		// Inspect all `{{ ... }}` expressions inside the else body for a literal system block.
		var emitted strings.Builder
		onlyLiterals := true
		for _, tag := range reJinjaTag.FindAllString(elseBody, -1) {
			if strings.HasPrefix(tag, "{{") {
				val, ok := evalSimpleJinjaExpr(trimJinjaExpr(tag), nil, nil)
				if !ok {
					onlyLiterals = false
					break
				}
				emitted.WriteString(val)
			}
		}
		if !onlyLiterals {
			continue
		}
		// Also include any raw text outside tags if no `{{ }}` was used.
		candidate := emitted.String()
		if candidate == "" {
			candidate = reJinjaTag.ReplaceAllString(elseBody, "")
		}
		for _, delim := range knownSystemBlocks {
			sIdx := strings.Index(candidate, delim.open)
			if sIdx < 0 {
				continue
			}
			rest := candidate[sIdx+len(delim.open):]
			eIdx := strings.Index(rest, delim.close)
			if eIdx < 0 {
				continue
			}
			prompt := strings.TrimSpace(rest[:eIdx])
			if prompt != "" {
				return prompt, true
			}
		}
	}
	return "", false
}

// extractMatchingElseBody scans from immediately after an `{% if ... %}` tag to find
// its depth-0 `{% else %}` ... `{% endif %}` body.
func extractMatchingElseBody(afterIf string) (string, bool) {
	depth := 1
	elseStart := -1
	for _, loc := range reJinjaTag.FindAllStringIndex(afterIf, -1) {
		tag := afterIf[loc[0]:loc[1]]
		if !strings.HasPrefix(tag, "{%") {
			continue
		}
		inner := trimJinjaTag(tag)
		switch {
		case strings.HasPrefix(inner, "if "):
			depth++
		case inner == "else" && depth == 1:
			elseStart = loc[1]
		case inner == "endif":
			depth--
			if depth == 0 {
				if elseStart >= 0 {
					return afterIf[elseStart:loc[0]], true
				}
				return "", false
			}
		}
	}
	return "", false
}

// --- Pattern 5: Safe detection of unconditional system blocks ---

var systemHeaderMarkers = []string{
	"<|im_start|>system",
	"<|start|>system",
	"<|system|>",
	"<|start_header_id|>system",
	"<|turn>system",
	"<start_of_turn>system",
	"<<SYS>>",
}

// hasUnconditionalSystemBlock reports whether tmpl (with macros and tools-only branches
// already stripped) emits any system turn header outside of a message-role conditional or
// message loop.
func hasUnconditionalSystemBlock(tmpl string) bool {
	// Track block nesting: whether we are inside a `for ... in messages` loop or an `if`
	// guarded by `messages`/`message`/`role`/`system` (and not its `else` branch).
	type blockKind int
	const (
		blockOther blockKind = iota
		blockMsgGuardedIf
		blockMsgLoop
	)
	var stack []blockKind
	inGuard := func() bool {
		for _, k := range stack {
			if k == blockMsgGuardedIf || k == blockMsgLoop {
				return true
			}
		}
		return false
	}

	containsSystemMarker := func(s string) bool {
		for _, marker := range systemHeaderMarkers {
			if strings.Contains(s, marker) {
				return true
			}
		}
		return false
	}

	pos := 0
	for _, loc := range reJinjaTag.FindAllStringIndex(tmpl, -1) {
		// Check raw text before this tag.
		if !inGuard() && containsSystemMarker(tmpl[pos:loc[0]]) {
			return true
		}
		pos = loc[1]
		tag := tmpl[loc[0]:loc[1]]
		if strings.HasPrefix(tag, "{{") {
			if !inGuard() && containsSystemMarker(tag) {
				return true
			}
			continue
		}
		if strings.HasPrefix(tag, "{%") {
			inner := trimJinjaTag(tag)
			switch {
			case strings.HasPrefix(inner, "if "):
				cond := strings.TrimPrefix(inner, "if ")
				if isUserSystemMessageCond(cond) {
					stack = append(stack, blockMsgGuardedIf)
				} else {
					stack = append(stack, blockOther)
				}
			case strings.HasPrefix(inner, "elif "):
				if len(stack) > 0 {
					cond := strings.TrimPrefix(inner, "elif ")
					if isUserSystemMessageCond(cond) {
						stack[len(stack)-1] = blockMsgGuardedIf
					} else {
						stack[len(stack)-1] = blockOther
					}
				}
			case inner == "else":
				// Leaving the `if` branch: an `else` branch is NOT guarded by `role == 'system'`.
				if len(stack) > 0 && stack[len(stack)-1] == blockMsgGuardedIf {
					stack[len(stack)-1] = blockOther
				}
			case inner == "endif":
				if len(stack) > 0 {
					stack = stack[:len(stack)-1]
				}
			case strings.HasPrefix(inner, "for "):
				if strings.Contains(inner, "messages") || strings.Contains(inner, "ns.rest") {
					stack = append(stack, blockMsgLoop)
				} else {
					stack = append(stack, blockOther)
				}
			case inner == "endfor":
				if len(stack) > 0 {
					stack = stack[:len(stack)-1]
				}
			}
		}
	}
	if !inGuard() && containsSystemMarker(tmpl[pos:]) {
		return true
	}
	return false
}

func isUserSystemMessageCond(cond string) bool {
	hasMsgRef := strings.Contains(cond, "messages") || strings.Contains(cond, "message") || strings.Contains(cond, "role") || strings.Contains(cond, "system_message")
	return hasMsgRef
}

// --- Jinja parsing & rewriting helpers ---

var (
	reJinjaComment = regexp.MustCompile(`(?s)\{#-?.*?-?#\}`)
	reJinjaMacro   = regexp.MustCompile(`(?s)\{%-?\s*macro\b.*?-?%\}.*?\{%-?\s*endmacro\s*-?%\}`)
)

func stripJinjaComments(s string) string {
	return reJinjaComment.ReplaceAllString(s, "")
}

func stripJinjaMacros(s string) string {
	return reJinjaMacro.ReplaceAllString(s, "")
}

// stripToolsOnlyBranches removes `{% if tools %}...{% endif %}` blocks (keeping their
// `{% else %}` branch when present) so templates can be inspected under `tools = none`.
func stripToolsOnlyBranches(s string) string {
	var out strings.Builder
	pos := 0
	for pos < len(s) {
		loc := reJinjaTag.FindStringIndex(s[pos:])
		if loc == nil {
			out.WriteString(s[pos:])
			break
		}
		tagStart := pos + loc[0]
		tagEnd := pos + loc[1]
		tag := s[tagStart:tagEnd]
		if strings.HasPrefix(tag, "{%") {
			inner := trimJinjaTag(tag)
			if isToolsTruthyIf(inner) {
				out.WriteString(s[pos:tagStart])
				// Scan forward to matching depth-0 else / endif.
				depth := 1
				elseStart := -1
				endIdx := -1
				scan := tagEnd
				for scan < len(s) {
					nloc := reJinjaTag.FindStringIndex(s[scan:])
					if nloc == nil {
						break
					}
					ns := scan + nloc[0]
					ne := scan + nloc[1]
					nt := s[ns:ne]
					scan = ne
					if !strings.HasPrefix(nt, "{%") {
						continue
					}
					ni := trimJinjaTag(nt)
					switch {
					case strings.HasPrefix(ni, "if "):
						depth++
					case ni == "else" && depth == 1:
						elseStart = ne
					case ni == "endif":
						depth--
						if depth == 0 {
							if elseStart >= 0 {
								out.WriteString(stripToolsOnlyBranches(s[elseStart:ns]))
							}
							endIdx = ne
						}
					}
					if depth == 0 {
						break
					}
				}
				if endIdx >= 0 {
					pos = endIdx
					continue
				}
			}
		}
		out.WriteString(s[pos:tagEnd])
		pos = tagEnd
	}
	return out.String()
}

// isToolsTruthyIf reports whether a Jinja `if ...` tag tests that `tools` is truthy
// (such as `if tools`, `if tools is defined and tools`, or
// `if tools and tools is iterable and tools is not mapping`).
func isToolsTruthyIf(inner string) bool {
	if !strings.HasPrefix(inner, "if ") {
		return false
	}
	cond := strings.TrimSpace(strings.TrimPrefix(inner, "if "))
	if cond == "tools" {
		return true
	}
	if strings.HasPrefix(cond, "tools ") && !strings.Contains(cond, " or ") &&
		!strings.Contains(cond, "is none") && !strings.Contains(cond, "== none") {
		return true
	}
	return false
}

func trimJinjaTag(tag string) string {
	s := strings.TrimPrefix(tag, "{%")
	s = strings.TrimSuffix(s, "%}")
	s = strings.TrimPrefix(s, "-")
	s = strings.TrimSuffix(s, "-")
	return strings.TrimSpace(s)
}

func trimJinjaExpr(tag string) string {
	s := strings.TrimPrefix(tag, "{{")
	s = strings.TrimSuffix(s, "}}")
	s = strings.TrimPrefix(s, "-")
	s = strings.TrimSuffix(s, "-")
	return strings.TrimSpace(s)
}

// parseJinjaStringLiteral parses a single- or double-quoted Python/Jinja string literal
// starting at s[0], returning the unescaped string, the remainder after the closing quote,
// and whether parsing succeeded.
func parseJinjaStringLiteral(s string) (val string, rest string, ok bool) {
	if len(s) < 2 || (s[0] != '\'' && s[0] != '"') {
		return "", s, false
	}
	quote := s[0]
	var sb strings.Builder
	i := 1
	for i < len(s) {
		ch := s[i]
		if ch == '\\' && i+1 < len(s) {
			next := s[i+1]
			switch next {
			case 'n':
				sb.WriteByte('\n')
			case 'r':
				sb.WriteByte('\r')
			case 't':
				sb.WriteByte('\t')
			case '\\':
				sb.WriteByte('\\')
			case '\'':
				sb.WriteByte('\'')
			case '"':
				sb.WriteByte('"')
			default:
				sb.WriteByte('\\')
				sb.WriteByte(next)
			}
			i += 2
			continue
		}
		if ch == quote {
			return sb.String(), s[i+1:], true
		}
		sb.WriteByte(ch)
		i++
	}
	return "", s, false
}

// splitJinjaList splits a comma-separated Jinja list body (without outer `[` `]`),
// respecting string literals and nested parentheses/brackets.
func splitJinjaList(s string) ([]string, bool) {
	var items []string
	var cur strings.Builder
	depth := 0
	var quote byte
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if quote != 0 {
			cur.WriteByte(ch)
			if ch == '\\' && i+1 < len(s) {
				i++
				cur.WriteByte(s[i])
			} else if ch == quote {
				quote = 0
			}
			continue
		}
		switch ch {
		case '\'', '"':
			quote = ch
			cur.WriteByte(ch)
		case '(', '[', '{':
			depth++
			cur.WriteByte(ch)
		case ')', ']', '}':
			depth--
			if depth < 0 {
				return nil, false
			}
			cur.WriteByte(ch)
		case ',':
			if depth == 0 {
				if trimmed := strings.TrimSpace(cur.String()); trimmed != "" {
					items = append(items, trimmed)
				}
				cur.Reset()
			} else {
				cur.WriteByte(ch)
			}
		default:
			cur.WriteByte(ch)
		}
	}
	if quote != 0 || depth != 0 {
		return nil, false
	}
	if trimmed := strings.TrimSpace(cur.String()); trimmed != "" {
		items = append(items, trimmed)
	}
	return items, true
}

// evalSimpleJinjaExpr evaluates a string concatenation expression (`~` or `+`) composed of
// string literals, scalar variables in vars, and map lookups `mapName[key]` in maps.
func evalSimpleJinjaExpr(expr string, vars map[string]string, maps map[string]map[string]string) (string, bool) {
	s := strings.TrimSpace(expr)
	if s == "" {
		return "", false
	}

	var out strings.Builder
	for len(s) > 0 {
		s = strings.TrimSpace(s)
		if s == "" {
			break
		}
		if s[0] == '\'' || s[0] == '"' {
			lit, rest, ok := parseJinjaStringLiteral(s)
			if !ok {
				return "", false
			}
			out.WriteString(lit)
			s = strings.TrimSpace(rest)
		} else {
			// Read token up to `~` or `+` (outside brackets/quotes).
			tokEnd := 0
			depth := 0
			var quote byte
			for tokEnd < len(s) {
				ch := s[tokEnd]
				if quote != 0 {
					if ch == '\\' && tokEnd+1 < len(s) {
						tokEnd += 2
						continue
					}
					if ch == quote {
						quote = 0
					}
					tokEnd++
					continue
				}
				if ch == '\'' || ch == '"' {
					quote = ch
					tokEnd++
					continue
				}
				if ch == '[' || ch == '(' {
					depth++
					tokEnd++
					continue
				}
				if ch == ']' || ch == ')' {
					depth--
					tokEnd++
					continue
				}
				if depth == 0 && (ch == '~' || ch == '+') {
					break
				}
				tokEnd++
			}
			token := strings.TrimSpace(s[:tokEnd])
			s = strings.TrimSpace(s[tokEnd:])

			val, ok := resolveSimpleJinjaToken(token, vars, maps)
			if !ok {
				return "", false
			}
			out.WriteString(val)
		}

		if len(s) == 0 {
			break
		}
		if s[0] == '~' || s[0] == '+' {
			s = strings.TrimSpace(s[1:])
			if len(s) == 0 {
				return "", false
			}
			continue
		}
		// Unexpected trailing syntax (e.g. filters, function calls, conditionals).
		return "", false
	}
	return out.String(), true
}

func resolveSimpleJinjaToken(token string, vars map[string]string, maps map[string]map[string]string) (string, bool) {
	if token == "" {
		return "", false
	}
	if v, ok := vars[token]; ok {
		return v, true
	}
	// Map lookup: `mapName[keyExpr]`
	if lb := strings.IndexByte(token, '['); lb > 0 && strings.HasSuffix(token, "]") {
		mapName := strings.TrimSpace(token[:lb])
		keyExpr := strings.TrimSpace(token[lb+1 : len(token)-1])
		m, ok := maps[mapName]
		if !ok {
			return "", false
		}
		key, ok := evalSimpleJinjaExpr(keyExpr, vars, maps)
		if !ok {
			return "", false
		}
		val, ok := m[key]
		return val, ok
	}
	return "", false
}

// parseSimpleJinjaDict parses a flat Jinja dict body like `'low': 8, 'medium': 32, 'xhigh': 512`.
func parseSimpleJinjaDict(body string) map[string]string {
	items, ok := splitJinjaList(body)
	if !ok {
		return nil
	}
	res := make(map[string]string, len(items))
	for _, item := range items {
		colon := strings.IndexByte(item, ':')
		if colon < 0 {
			continue
		}
		kStr := strings.TrimSpace(item[:colon])
		vStr := strings.TrimSpace(item[colon+1:])
		key, rest, ok := parseJinjaStringLiteral(kStr)
		if !ok || strings.TrimSpace(rest) != "" {
			continue
		}
		if vLit, vRest, ok := parseJinjaStringLiteral(vStr); ok && strings.TrimSpace(vRest) == "" {
			res[key] = vLit
		} else if vStr != "" && !strings.ContainsAny(vStr, " \t()[]{}") {
			res[key] = vStr
		}
	}
	return res
}

// formatStrftime formats t using common Python strftime directives.
func formatStrftime(t time.Time, pyFmt string) string {
	var sb strings.Builder
	for i := 0; i < len(pyFmt); i++ {
		if pyFmt[i] == '%' && i+1 < len(pyFmt) {
			i++
			switch pyFmt[i] {
			case 'Y':
				sb.WriteString(t.Format("2006"))
			case 'm':
				sb.WriteString(t.Format("01"))
			case 'd':
				sb.WriteString(t.Format("02"))
			case 'b':
				sb.WriteString(t.Format("Jan"))
			case 'B':
				sb.WriteString(t.Format("January"))
			case 'a':
				sb.WriteString(t.Format("Mon"))
			case 'A':
				sb.WriteString(t.Format("Monday"))
			case 'H':
				sb.WriteString(t.Format("15"))
			case 'M':
				sb.WriteString(t.Format("04"))
			case 'S':
				sb.WriteString(t.Format("05"))
			case 'Z':
				sb.WriteString(t.Format("MST"))
			case '%':
				sb.WriteByte('%')
			default:
				fmt.Fprintf(&sb, "%%%c", pyFmt[i])
			}
			continue
		}
		sb.WriteByte(pyFmt[i])
	}
	return sb.String()
}

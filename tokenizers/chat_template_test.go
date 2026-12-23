package tokenizers_test

import (
	"errors"
	"testing"
	"testing/fstest"
	"time"

	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/tokenizers"
)

const museGlimmerTemplateSnippet = `{%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set cutoff_date = cutoff_date | default('2026-02-28') -%}
{%- set current_date = current_date | default(strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- macro render_valid_recipients(tools) -%}
    {%- set rns = namespace(recipients=[]) -%}
    {{- 'Use the appropriate recipient for each message:\n\n' -}}
    {%- set rns.recipients = rns.recipients + ['"self"'] -%}
    {{- '- "self": private reasoning and tool planning.\n' -}}
    {%- set rns.recipients = rns.recipients + ['"commentary"'] -%}
    {{- '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n' -}}
    {%- if tools -%}
        {%- set rns.recipients = rns.recipients + ['"tool"'] -%}
        {{- '- "tool" or "[tool name]": the name of the tool to call.\n' -}}
    {%- endif -%}
    {%- set rns.recipients = rns.recipients + ['"user"'] -%}
    {{- '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n' -}}
    {{- '\n# Valid recipients: ' ~ rns.recipients | join(', ') ~ '.' -}}
{%- endmacro -%}
{{- bos_token -}}
{%- set ns = namespace(instructions=none, rest=messages) -%}
{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {%- set ns.instructions = messages[0]['content'] -%}
    {%- set ns.rest = messages[1:] -%}
{%- endif -%}
{%- set sys = namespace(parts=['You are an open source large language model trained by Meta Superintelligence Labs', 'Knowledge cutoff: ' ~ cutoff_date ~ '.']) -%}
{%- if current_date -%}
    {%- set sys.parts = sys.parts + ['Current date: ' ~ current_date ~ '.'] -%}
{%- endif -%}
{%- if ns.instructions -%}
    {%- set sys.parts = sys.parts + [ns.instructions] -%}
{%- endif -%}
{%- if tools -%}
    {%- set sys.parts = sys.parts + [render_tool_defs(tools) | trim] -%}
{%- endif -%}
{%- if response_format is defined and response_format is mapping -%}
    {%- set sys.parts = sys.parts + ['json schema'] -%}
{%- endif -%}
{%- if 'reasoning strength:' not in ((ns.instructions if ns.instructions else '') | lower) -%}
    {%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.'] -%}
{%- endif -%}
{%- set sys.parts = sys.parts + [render_valid_recipients(tools) | trim] -%}
{{- '<|start|>system<|message|>' ~ sys.parts | join('\n\n') ~ '<|eot|>' -}}
`

func TestExtractDefaultSystemPrompt_MuseGlimmer(t *testing.T) {
	// Without date: omits `Current date:` deterministically.
	got, err := tokenizers.ExtractDefaultSystemPrompt(museGlimmerTemplateSnippet)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	wantNoDate := "You are an open source large language model trained by Meta Superintelligence Labs\n\n" +
		"Knowledge cutoff: 2026-02-28.\n\n" +
		"Reasoning strength: 512.\n\n" +
		"Use the appropriate recipient for each message:\n\n" +
		"- \"self\": private reasoning and tool planning.\n" +
		"- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" +
		"- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" +
		"# Valid recipients: \"self\", \"commentary\", \"user\"."
	if got != wantNoDate {
		t.Fatalf("Muse Glimmer prompt (no date) mismatch:\ngot:\n%s\n\nwant:\n%s", got, wantNoDate)
	}

	// With explicit date: includes `Current date: 2026-12-22.`.
	date := time.Date(2026, 12, 22, 17, 13, 42, 0, time.UTC)
	gotDated, err := tokenizers.ExtractDefaultSystemPrompt(museGlimmerTemplateSnippet, tokenizers.DefaultSystemPromptOptions{Date: date})
	if err != nil {
		t.Fatalf("unexpected error (dated): %v", err)
	}
	wantDated := "You are an open source large language model trained by Meta Superintelligence Labs\n\n" +
		"Knowledge cutoff: 2026-02-28.\n\n" +
		"Current date: 2026-12-22.\n\n" +
		"Reasoning strength: 512.\n\n" +
		"Use the appropriate recipient for each message:\n\n" +
		"- \"self\": private reasoning and tool planning.\n" +
		"- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" +
		"- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" +
		"# Valid recipients: \"self\", \"commentary\", \"user\"."
	if gotDated != wantDated {
		t.Fatalf("Muse Glimmer prompt (dated) mismatch:\ngot:\n%s\n\nwant:\n%s", gotDated, wantDated)
	}
}

func TestExtractDefaultSystemPrompt_CommonTemplates(t *testing.T) {
	tests := []struct {
		name    string
		tmpl    string
		date    time.Time
		want    string
		wantErr error
	}{
		{
			name: "Qwen2.5 else fallback",
			tmpl: `{%- if tools %}
{{- '<|im_start|>system\n# Tools<|im_end|>\n' }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}`,
			want: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
		},
		{
			name: "Explicit default_system_prompt variable",
			tmpl: `{% set default_system_prompt = "You are a helpful coding assistant." %}
{% if messages[0].role == 'system' %}{{ messages[0].content }}{% else %}{{ default_system_prompt }}{% endif %}`,
			want: "You are a helpful coding assistant.",
		},
		{
			name: "Llama 3.1 header with date",
			tmpl: `{{- bos_token }}
{%- set date_string = strftime_now("%d %b %Y") %}
{{- "<|start_header_id|>system<|end_header_id|>\n\n" }}
{{- "Cutting Knowledge Date: December 2023\n" }}
{{- "Today Date: " + date_string + "\n\n" }}
{{- "<|eot_id|>" }}`,
			date: time.Date(2026, 12, 22, 0, 0, 0, 0, time.UTC),
			want: "Cutting Knowledge Date: December 2023\nToday Date: 22 Dec 2026",
		},
		{
			name: "Qwen3.5 no default system prompt",
			tmpl: `{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n# Tools' }}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- endfor %}`,
			want: "",
		},
		{
			name: "Phi-3.5 no default system prompt",
			tmpl: `{% for message in messages %}{% if message['role'] == 'system' and message['content'] %}{{'<|system|>\n' + message['content'] + '<|end|>\n'}}{% elif message['role'] == 'user' %}{{'<|user|>\n' + message['content'] + '<|end|>\n'}}{% endif %}{% endfor %}`,
			want: "",
		},
		{
			name: "Gemma 2 rejects system role (no default)",
			tmpl: `{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{{ '<start_of_turn>' + message['role'] + '\n' + message['content'] + '<end_of_turn>\n' }}{% endfor %}`,
			want: "",
		},
		{
			name: "Custom unrecognized unconditional system block returns ErrUnsupportedChatTemplate",
			tmpl: `{{- '<|im_start|>system\n' + custom_python_helper(env_mode, 42) + '<|im_end|>\n' -}}
{%- for message in messages %}{{- message.content }}{%- endfor %}`,
			wantErr: tokenizers.ErrUnsupportedChatTemplate,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var opts []tokenizers.DefaultSystemPromptOptions
			if !tc.date.IsZero() {
				opts = append(opts, tokenizers.DefaultSystemPromptOptions{Date: tc.date})
			}
			got, err := tokenizers.ExtractDefaultSystemPrompt(tc.tmpl, opts...)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("got err=%v, want %v (got prompt=%q)", err, tc.wantErr, got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestReadChatTemplate_EmbedRepo(t *testing.T) {
	t.Run("prefers chat_template.jinja", func(t *testing.T) {
		fsys := fstest.MapFS{
			"chat_template.jinja":   {Data: []byte(`{% set default_system_prompt = "From jinja file" %}`)},
			"tokenizer_config.json": {Data: []byte(`{"chat_template": "{% set default_system_prompt = 'From json' %}"}`)},
		}
		repo := hub.NewEmbed(fsys, ".")
		prompt, err := tokenizers.DefaultSystemPrompt(repo)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if prompt != "From jinja file" {
			t.Fatalf("got %q, want %q", prompt, "From jinja file")
		}
	})

	t.Run("reads list chat_template in tokenizer_config.json", func(t *testing.T) {
		fsys := fstest.MapFS{
			"tokenizer_config.json": {Data: []byte(`{"chat_template": [{"name": "tool_use", "template": "other"}, {"name": "default", "template": "{% set default_system_prompt = 'Default entry' %}"}]}`)},
		}
		repo := hub.NewEmbed(fsys, ".")
		prompt, err := tokenizers.DefaultSystemPrompt(repo)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if prompt != "Default entry" {
			t.Fatalf("got %q, want %q", prompt, "Default entry")
		}
	})

	t.Run("missing chat template returns ErrNoChatTemplate", func(t *testing.T) {
		fsys := fstest.MapFS{
			"tokenizer_config.json": {Data: []byte(`{"model_max_length": 4096}`)},
		}
		repo := hub.NewEmbed(fsys, ".")
		_, err := tokenizers.DefaultSystemPrompt(repo)
		if !errors.Is(err, tokenizers.ErrNoChatTemplate) {
			t.Fatalf("got err=%v, want ErrNoChatTemplate", err)
		}
	})
}

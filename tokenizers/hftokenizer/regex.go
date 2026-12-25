package hftokenizer

import (
	"regexp"
	"strings"
	"sync"
)

// Contents of the character classes that match Unicode in HuggingFace tokenizers, but only ASCII in RE2.
const (
	unicodeSpace = `\t\n\x0b\f\r\x{85}\p{Z}`
	unicodeDigit = `\p{Nd}`
	unicodeWord  = `\p{L}\p{M}\p{Nd}\p{Nl}\p{Pc}` +
		`\x{24b6}-\x{24e9}\x{1f130}-\x{1f149}\x{1f150}-\x{1f169}\x{1f170}-\x{1f189}` + // Letters in circles and squares.
		`\x{200c}\x{200d}` // Zero-width (non-)joiner.
)

const (
	// maxCachedHFRegexes bounds memory used by the global compiled-regex cache
	// when loading many or untrusted tokenizer.json files.
	maxCachedHFRegexes = 256
	// maxCachedHFRegexLen avoids pinning oversized patterns (or their expanded compile errors) in memory.
	maxCachedHFRegexLen = 4096
)

// hfRegexCache caches the result of compileHFRegex by pattern, because it's called for every encoded text.
var hfRegexCache = struct {
	mu      sync.RWMutex
	entries map[string]compiledHFRegex
}{
	entries: make(map[string]compiledHFRegex),
}

type compiledHFRegex struct {
	re  *regexp.Regexp
	err error
}

// compileHFRegex compiles a regex from tokenizer.json, see translateHFRegex.
func compileHFRegex(pattern string) (*regexp.Regexp, error) {
	if len(pattern) <= maxCachedHFRegexLen {
		hfRegexCache.mu.RLock()
		compiled, ok := hfRegexCache.entries[pattern]
		hfRegexCache.mu.RUnlock()
		if ok {
			return compiled.re, compiled.err
		}
	}

	re, err := regexp.Compile(translateHFRegex(pattern))
	if len(pattern) <= maxCachedHFRegexLen {
		hfRegexCache.mu.Lock()
		if _, exists := hfRegexCache.entries[pattern]; !exists {
			if len(hfRegexCache.entries) >= maxCachedHFRegexes {
				for k := range hfRegexCache.entries {
					delete(hfRegexCache.entries, k)
					break
				}
			}
			hfRegexCache.entries[pattern] = compiledHFRegex{re: re, err: err}
		}
		hfRegexCache.mu.Unlock()
	}
	return re, err
}

// translateHFRegex rewrites the parts of a regex for HuggingFace tokenizers (Oniguruma syntax) that mean something
// else in RE2: `\s`, `\d` and `\w` match Unicode, and a class can contain other classes, as in `[^(\s|[.,])]`.
// Negated classes within a class are left as they are.
func translateHFRegex(pattern string) string {
	var sb strings.Builder
	depth := 0 // Of nested classes.
	for i := 0; i < len(pattern); i++ {
		rest := pattern[i:]
		switch {
		case strings.HasPrefix(rest, `\Q`):
			end := strings.Index(rest[2:], `\E`)
			if end < 0 {
				sb.WriteString(rest)
				i = len(pattern)
			} else {
				sb.WriteString(rest[:2+end+2])
				i += 2 + end + 1
			}
		case rest[0] == '\\' && len(rest) > 1:
			i++
			var class string
			switch rest[1] | 0x20 {
			case 's':
				class = unicodeSpace
			case 'd':
				class = unicodeDigit
			case 'w':
				class = unicodeWord
			}
			switch isNegated := rest[1] < 'a'; {
			case class == "" || isNegated && depth > 0:
				sb.WriteString(rest[:2])
			case depth > 0:
				sb.WriteString(class)
			case isNegated:
				sb.WriteString("[^" + class + "]")
			default:
				sb.WriteString("[" + class + "]")
			}
		case depth == 0 && rest[0] == '[':
			depth = 1
			// A "]" that comes first is a literal.
			prefix := "["
			for _, p := range []string{"[^]", "[]", "[^"} {
				if strings.HasPrefix(rest, p) {
					prefix = p
					break
				}
			}
			sb.WriteString(prefix)
			i += len(prefix) - 1
		case depth > 0 && strings.HasPrefix(rest, "[:"):
			end := strings.Index(rest[2:], ":]")
			if end < 0 {
				return pattern
			}
			sb.WriteString(rest[:2+end+2])
			i += 2 + end + 1
		case depth > 0 && rest[0] == '[' && !strings.HasPrefix(rest, "[^"):
			depth++
			// A "]" or "-" at the start of a nested class is a literal; escape it so flattening
			// doesn't close the outer class or turn "-" into a character range.
			if len(rest) > 1 && (rest[1] == ']' || rest[1] == '-') {
				sb.WriteByte('\\')
				sb.WriteByte(rest[1])
				i++
			}
		case depth > 1 && rest[0] == '-' && len(rest) > 1 && rest[1] == ']':
			// A "-" at the end of a nested class is a literal; escape it before dropping the inner "]".
			sb.WriteString(`\-`)
		case depth > 0 && rest[0] == ']':
			if depth--; depth == 0 {
				sb.WriteByte(']')
			}
		default:
			sb.WriteByte(rest[0])
		}
	}
	if depth != 0 {
		// Unbalanced brackets (e.g., an RE2-style literal "[" inside a class); keep original pattern.
		return pattern
	}
	return sb.String()
}

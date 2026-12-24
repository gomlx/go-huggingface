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

// hfRegexes caches the result of compileHFRegex by pattern, because it's called for every encoded text.
var hfRegexes sync.Map

type compiledHFRegex struct {
	re  *regexp.Regexp
	err error
}

// compileHFRegex compiles a regex from tokenizer.json, see translateHFRegex.
func compileHFRegex(pattern string) (*regexp.Regexp, error) {
	cached, ok := hfRegexes.Load(pattern)
	if !ok {
		re, err := regexp.Compile(translateHFRegex(pattern))
		cached, _ = hfRegexes.LoadOrStore(pattern, compiledHFRegex{re, err})
	}
	compiled := cached.(compiledHFRegex)
	return compiled.re, compiled.err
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
		case rest[0] == '\\' && len(rest) > 1:
			i++
			class := map[byte]string{'s': unicodeSpace, 'd': unicodeDigit, 'w': unicodeWord}[rest[1]|0x20]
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
		case depth > 0 && rest[0] == '[' && !strings.HasPrefix(rest, "[:") && !strings.HasPrefix(rest, "[^"):
			depth++
		case depth > 0 && strings.HasPrefix(rest, "[:"):
			end := strings.Index(rest, ":]")
			if end < 0 {
				return pattern
			}
			sb.WriteString(rest[:end+2])
			i += end + 1
		case depth > 0 && rest[0] == ']':
			if depth--; depth == 0 {
				sb.WriteByte(']')
			}
		default:
			sb.WriteByte(rest[0])
		}
	}
	return sb.String()
}

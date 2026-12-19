"""
Phase 2B: Speaker Segmentation
Segments transcripts by speaker role (Management vs Analysts)
ROBUST VERSION - Handles real transcript formats

FIXES APPLIED:
1. Improved Q&A section detection with more patterns
2. Better fallback when no Q&A section found
3. Enhanced analyst extraction from Q&A
4. Question-based extraction as last resort
"""

import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from datetime import datetime
import sys
from tqdm import tqdm

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config import PROCESSED_DATA_DIR, LOGS_DIR


class SpeakerSegmenter:
    """
    Segments earnings call transcripts by speaker role
    ROBUST: Handles multiple real-world transcript formats
    """
    
    def __init__(self):
        self.input_dir = PROCESSED_DATA_DIR / 'transcripts'
        self.output_dir = PROCESSED_DATA_DIR / 'transcripts'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_file = LOGS_DIR / 'preprocessing' / 'speaker_segmentation.log'
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.segmentation_stats = {
            'total_processed': 0,
            'successfully_segmented': 0,
            'failed': 0,
            'avg_management_words': 0,
            'avg_analyst_words': 0,
            'avg_ratio': 0,
            'fallback_used': 0,  # Track how many used fallback segmentation
        }
        
        # ROBUST PATTERNS for real transcripts
        self.management_patterns = [
            # Executive titles
            r'(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+)\s*[-–—]\s*(?:CEO|CFO|COO|CTO|President|Chairman|Chief)',
            r'(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+),\s*(?:CEO|CFO|COO|President|Chairman)',
            
            # Operator/Moderator
            r'(?:^|\n)(Operator):',
            r'(?:^|\n)(Moderator):',
            
            # Section headers
            r'Prepared Remarks?:?',
            r'Management Discussion:?',
            r'Opening Remarks?:?',
            r'Company Representatives?:?',
            
            # Generic management speaker
            r'(?:^|\n)(Management):',
            r'(?:^|\n)(Executive):',
        ]
        
        self.analyst_patterns = [
            # Analyst with firm
            r'(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+)\s*[-–—]\s*(?:Analyst|Morgan Stanley|Goldman Sachs|JP Morgan|Bank of America|Citi|Barclays|UBS|Credit Suisse|Deutsche Bank|Wells Fargo|RBC|BMO)',
            r'(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+),\s*(?:Analyst)',
            
            # Q&A section markers
            r'Q&A|Question-and-Answer|Questions? and Answers?',
            r'Analyst Questions?:?',
            r'Question Session:?',
            
            # Generic analyst speaker
            r'(?:^|\n)(Analyst):',
            r'(?:^|\n)(Question):',
            
            # Specific question indicators
            r'(?:^|\n)Q:',
            r'(?:^|\n)Question\s+\d+:',
        ]
    

    # ── Turn-based segmentation (primary) ───────────────────────────────
    # Transcripts are laid out as "Speaker Name / blank line / speech". Parsing
    # those turns is far more reliable than guessing from Q&A keywords: the old
    # keyword split hit the operator's intro ("a question-and-answer session
    # will follow") in ~26% of calls and discarded most of the call.
    _NOT_A_SPEAKER = {
        'company participants', 'conference call participants', 'corporate participants',
        'participants', 'presentation', 'question-and-answer session',
        'questions and answers', 'q&a', 'executives', 'analysts',
    }
    _QA_START_RE = re.compile(
        r"(?:our|the|your) (?:first|1st) question|first question (?:comes|is coming|will come|today)"
        r"|questions? (?:today )?(?:will )?(?:comes?|is coming|come) from|(?:comes|come) from the line of"
        r"|(?:take|have) (?:the|our|your)? ?(?:first |next )?question from"
        r"|now (?:open|turn) (?:it |the (?:call|line|floor) )?(?:up )?(?:for|to) (?:your )?questions"
        r"|begin the question[- ]and[- ]answer|conducting a question[- ]and[- ]answer",
        re.IGNORECASE,
    )
    # Operator turns that are nothing but an introduction: "Jane Doe from Bank X."
    _INTRO_ONLY_RE = re.compile(r"^[A-Z][\w'.-]+(?: [A-Z][\w'.-]+){0,3},? (?:from|with|of) [A-Z][^.?!]{1,60}\.?$")
    _ANNOUNCEMENT_RE = re.compile(
        r"will (?:follow|be (?:conducted|held|a)|take place)|later|at the (?:end|conclusion)"
        r"|following (?:the|our) (?:presentation|prepared|remarks)|after (?:the|our) (?:presentation|prepared)"
        r"|instructions will", re.IGNORECASE,
    )

    @classmethod
    def _is_speaker_line(cls, block):
        line = block.strip()
        if not line or '\n' in line or len(line) > 60:
            return False
        if line.lower().rstrip(':') in cls._NOT_A_SPEAKER:
            return False
        if re.search(r'[.?!,;]$|\d', line):
            return False
        words = line.rstrip(':').split()
        if not 1 <= len(words) <= 7:
            return False
        return words[0][:1].isupper()

    def parse_turns(self, text):
        """Return [(speaker, speech)] or [] if the text has no turn structure."""
        blocks = [b.strip() for b in re.split(r'\n\s*\n', text) if b.strip()]
        turns, speaker, buf = [], None, []
        for block in blocks:
            if self._is_speaker_line(block):
                if speaker and buf:
                    turns.append((speaker, ' '.join(buf)))
                speaker, buf = block.rstrip(':').strip(), []
            elif speaker:
                buf.append(' '.join(block.split()))
        if speaker and buf:
            turns.append((speaker, ' '.join(buf)))
        return turns

    def segment_by_turns(self, text):
        """
        Q&A starts at the operator's hand-over ("our first question comes from…")
        or, if there is none, at the first *new* speaker who asks a short question.
        Management = everyone who spoke before Q&A + anyone answering in Q&A.
        Analyst = a new Q&A speaker who mostly asks questions, or whom the
        operator hands the floor to. Operator lines are excluded from both.
        Returns (management_text, analyst_text) or None if not applicable.
        """
        turns = self.parse_turns(text)
        if len(turns) < 4:
            return None
        is_op = [sp.lower() in ('operator', 'moderator', 'coordinator') for sp, _ in turns]
        has_q = ['?' in speech for _, speech in turns]
        n_words = [len(speech.split()) for _, speech in turns]

        qa_start = None
        seen_non_op = False
        for i, ((_, speech), op) in enumerate(zip(turns, is_op)):
            if op and seen_non_op and (self._QA_START_RE.search(speech)
                                       or self._INTRO_ONLY_RE.match(speech.strip())):
                qa_start = i
                break
            seen_non_op = seen_non_op or not op
        if qa_start is None:  # e.g. IR hands over to analysts, no operator
            seen = set()
            for i, (sp, _) in enumerate(turns):
                if is_op[i]:
                    continue
                if seen and sp not in seen and has_q[i] and n_words[i] < 300:
                    qa_start = i
                    break
                seen.add(sp)
        if qa_start is None:
            qa_start = len(turns)

        management = {sp for (sp, _), op in zip(turns[:qa_start], is_op[:qa_start]) if not op}
        if not management:
            return None
        by_speaker = {}
        for i in range(qa_start, len(turns)):
            if not is_op[i]:
                by_speaker.setdefault(turns[i][0], []).append(i)
        analysts = set()
        for sp, idx in by_speaker.items():
            if sp in management:
                continue
            q_rate = np.mean([has_q[i] for i in idx])
            after_op = any(i > 0 and is_op[i - 1] for i in idx)
            if 'analyst' in sp.lower() or q_rate >= 0.5 or after_op:
                analysts.add(sp)

        mgmt_parts, analyst_parts = [], []
        for (sp, speech), op in zip(turns, is_op):
            if op:
                continue
            (analyst_parts if sp in analysts else mgmt_parts).append(speech)
        self.segmentation_stats['turn_based'] = self.segmentation_stats.get('turn_based', 0) + 1
        return ' '.join(mgmt_parts), ' '.join(analyst_parts)

    def _find_qa_split(self, text):
        """Fallback Q&A start for unstructured text: skip intro announcements."""
        strong = self._QA_START_RE.search(text)
        if strong:
            return strong.start()
        qa_markers = re.compile(
            r'Questions?\s+and\s+Answers?|Q\s*&\s*A\b|Question\s+Session|Question-and-Answer'
            r'|Analyst\s+Questions?|Questions?\s+from\s+Analysts?', re.IGNORECASE)
        for m in qa_markers.finditer(text):
            sentence = text[max(0, m.start() - 150): m.end() + 100]
            if not self._ANNOUNCEMENT_RE.search(sentence):
                return m.start()
        return None

    def segment_by_sections(self, text):
        """
        Method 1: Segment by section headers (prepared remarks vs Q&A)
        
        IMPROVED VERSION:
        - More comprehensive Q&A markers
        - Fallback to speaker-based segmentation
        - Question extraction as last resort
        """
        management_text = ""
        analyst_text = ""
        
        # ── IMPROVED Q&A MARKERS ────────────────────────────────────
        # Real transcripts use many different formats
        _unused_markers = [  # kept for reference; see _find_qa_split
            r'Questions?\s+and\s+Answers?',      # Standard
            r'Q\s*&\s*A\s+Session',               # Q&A Session
            r'Q\s*&\s*A\b',                       # Just Q&A
            r'Question\s+Session',                 # Question Session
            r'Question-and-Answer',                # Hyphenated
            r'Analyst\s+Questions?',               # Analyst Questions
            r'Questions?\s+from\s+Analysts?',      # Questions from Analysts
            r'(?:^|\n)Operator:\s*(?:Thank you|We will now|Our next question)',  # Operator transition
        ]
        
        qa_split = self._find_qa_split(text)

        if qa_split:
            # Q&A found: analyst = question sentences; everything else (prepared
            # remarks + management's answers) stays with management instead of
            # being discarded as the old version did.
            qa_section = text[qa_split:]
            questions = re.findall(r'[^.!?\n]*\?', qa_section)
            analyst_text = ' '.join(q.strip() for q in questions)
            answers = qa_section
            for q in questions:
                answers = answers.replace(q, ' ', 1)
            management_text = text[:qa_split] + ' ' + answers
        else:
            # ── FALLBACK: No clear Q&A section ─────────────────────
            # Many real transcripts don't have explicit section markers
            # Use speaker-based segmentation instead
            self.segmentation_stats['fallback_used'] += 1
            
            management_text, analyst_text = self.segment_by_speakers(text)
            
            # If STILL no analyst text found, extract questions
            if not analyst_text or len(analyst_text.split()) < 20:
                # Extract all question blocks (text containing ?)
                question_blocks = re.findall(
                    r'[^.!?]*\?[^.!?]*',  # Match sentences with ?
                    text
                )
                if question_blocks and len(question_blocks) >= 3:
                    # Only use questions if we found a reasonable number
                    analyst_text = ' '.join(question_blocks)
                    # Remove those blocks from management
                    for q in question_blocks:
                        management_text = management_text.replace(q, '', 1)
        
        return management_text, analyst_text
    
    def segment_by_speakers(self, text):
        """
        Method 2: Segment by speaker names/titles
        Used as fallback when no clear Q&A section exists
        """
        lines = text.split('\n')
        
        management_lines = []
        analyst_lines = []
        current_speaker = 'unknown'
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if line identifies a speaker
            is_mgmt = any(re.search(pat, line, re.IGNORECASE) 
                         for pat in self.management_patterns)
            is_analyst = any(re.search(pat, line, re.IGNORECASE) 
                           for pat in self.analyst_patterns)
            
            if is_mgmt and not is_analyst:
                current_speaker = 'management'
                management_lines.append(line)
            elif is_analyst and not is_mgmt:
                current_speaker = 'analyst'
                analyst_lines.append(line)
            else:
                # Continuation of previous speaker
                if current_speaker == 'management':
                    management_lines.append(line)
                elif current_speaker == 'analyst':
                    analyst_lines.append(line)
                else:
                    # Default to management if unclear
                    management_lines.append(line)
        
        management_text = ' '.join(management_lines)
        analyst_text = ' '.join(analyst_lines)
        
        return management_text, analyst_text
    
    def _extract_analyst_from_qa(self, qa_text):
        """
        Extract analyst portions from Q&A section
        
        IMPROVED VERSION:
        - Better question pattern matching
        - Multiple extraction strategies
        - Falls back to question sentences if needed
        """
        analyst_parts = []
        
        # ── IMPROVED QUESTION PATTERNS ─────────────────────────────
        question_patterns = [
            # Standard analyst intro with firm name
            r'(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+)\s*[-–—]\s*(?:Analyst|Morgan Stanley|Goldman Sachs|JP\s*Morgan|Bank of America|Citi|Citigroup|Barclays|UBS|Credit Suisse|Deutsche Bank|Wells Fargo|RBC|BMO|Jefferies|Piper)',
            
            # Analyst without firm
            r'(?:^|\n)([A-Z][a-z]+ [A-Z][a-z]+),?\s*Analyst',
            
            # Question markers
            r'(?:^|\n)Q:',
            r'(?:^|\n)Question\s+\d+:',
            r'(?:^|\n)Analyst:',
            
            # Operator introducing analyst/question
            r'(?:^|\n)Operator:\s*(?:Our next question|The next question|Thank you)',
        ]
        
        # Try each pattern
        for pattern in question_patterns:
            parts = re.split(pattern, qa_text, flags=re.IGNORECASE)
            if len(parts) > 1:
                # Take the parts AFTER the pattern (the actual questions)
                # Skip first part (before first match) and take every other part
                analyst_parts.extend(parts[1::2] if len(parts) > 2 else [parts[1]])
        
        # If no patterns matched, just look for question sentences
        if not analyst_parts:
            # Find sentences containing question marks
            questions = re.findall(
                r'[^.!?]*\?[^.!?]*',
                qa_text
            )
            if questions:
                analyst_parts = questions
        
        return ' '.join(analyst_parts)
    
    def segment_transcript(self, transcript_dict):
        """
        Segment a single transcript using multiple methods
        """
        try:
            full_text = transcript_dict.get('full_text_cleaned', '')
            
            if not full_text:
                return None
            
            # Method 1: real speaker turns; Method 2: keyword fallback for
            # unstructured text (e.g. a transcript pasted as one paragraph).
            by_turns = self.segment_by_turns(full_text)
            if by_turns is not None:
                management_text, analyst_text = by_turns
                method = 'turns'
            else:
                management_text, analyst_text = self.segment_by_sections(full_text)
                method = 'keywords'
            management_text = ' '.join(management_text.split())
            analyst_text = ' '.join(analyst_text.split())
            
            # Calculate word counts
            mgmt_words = len(management_text.split())
            analyst_words = len(analyst_text.split())
            
            # Calculate statistics
            mgmt_utterances = len(re.findall(r'[.!?]+', management_text))
            analyst_utterances = len(re.findall(r'[.!?]+', analyst_text))
            
            ratio = mgmt_words / analyst_words if analyst_words > 0 else 0
            
            segmented = {
                **transcript_dict,
                'management_text': management_text,
                'analyst_text': analyst_text,
                'management_word_count': mgmt_words,
                'analyst_word_count': analyst_words,
                'management_utterances': mgmt_utterances,
                'analyst_utterances': analyst_utterances,
                'management_analyst_ratio': ratio,
                'segmentation_method': method,
                'segmentation_timestamp': datetime.now().isoformat()
            }
            
            return segmented
            
        except Exception as e:
            self._log_error(f"Error segmenting {transcript_dict.get('ticker', 'UNKNOWN')}: {e}")
            return None
    
    def segment_all_transcripts(self):
        """
        Segment all cleaned transcripts
        """
        print("="*60)
        print("PHASE 2B: SPEAKER SEGMENTATION")
        print("="*60)
        print()
        
        # Load cleaned transcripts
        cleaned_file = self.input_dir / 'transcripts_cleaned.json'
        
        if not cleaned_file.exists():
            print(f"❌ Cleaned transcripts not found: {cleaned_file}")
            return None
        
        print(f"📂 Loading cleaned transcripts from: {cleaned_file}")
        
        with open(cleaned_file, 'r', encoding='utf-8') as f:
            cleaned_transcripts = json.load(f)
        
        print(f"✅ Loaded {len(cleaned_transcripts)} cleaned transcripts")
        print()
        
        # Segment each transcript
        segmented_transcripts = []
        
        print("🗣️  Segmenting speakers...")
        for transcript in tqdm(cleaned_transcripts, desc="Segmenting"):
            segmented = self.segment_transcript(transcript)
            
            if segmented:
                segmented_transcripts.append(segmented)
                self.segmentation_stats['successfully_segmented'] += 1
            else:
                self.segmentation_stats['failed'] += 1
            
            self.segmentation_stats['total_processed'] += 1
        
        print()
        
        # Calculate averages
        if segmented_transcripts:
            self.segmentation_stats['avg_management_words'] = np.mean([
                t['management_word_count'] for t in segmented_transcripts
            ])
            self.segmentation_stats['avg_analyst_words'] = np.mean([
                t['analyst_word_count'] for t in segmented_transcripts
            ])
            
            # Only calculate ratio for transcripts with analyst words
            ratios = [
                t['management_analyst_ratio'] for t in segmented_transcripts
                if t['management_analyst_ratio'] > 0
            ]
            if ratios:
                self.segmentation_stats['avg_ratio'] = np.mean(ratios)
        
        # Display summary
        self._display_summary()
        
        return segmented_transcripts
    
    def save_segmented_transcripts(self, segmented_transcripts):
        """
        Save segmented transcripts
        """
        if not segmented_transcripts:
            print("❌ No segmented transcripts to save")
            return False
        
        try:
            print()
            print("="*60)
            print("💾 SAVING SEGMENTED TRANSCRIPTS")
            print("="*60)
            print()
            
            # Save as JSON
            json_path = self.output_dir / 'transcripts_segmented.json'
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(segmented_transcripts, f, indent=2, ensure_ascii=False)
            
            print(f"✅ JSON saved: {json_path}")
            print(f"   Size: {json_path.stat().st_size / (1024*1024):.2f} MB")
            
            # Save metadata CSV
            metadata_fields = [
                'ticker', 'company_name', 'quarter', 'date',
                'management_word_count', 'analyst_word_count',
                'management_analyst_ratio', 'segmentation_timestamp'
            ]
            
            df = pd.DataFrame(segmented_transcripts)[metadata_fields]
            csv_path = self.output_dir / 'transcripts_segmented_metadata.csv'
            df.to_csv(csv_path, index=False)
            
            print(f"✅ Metadata CSV saved: {csv_path}")
            
            # Save statistics
            stats_path = self.output_dir / 'segmentation_statistics.json'
            with open(stats_path, 'w') as f:
                json.dump(self.segmentation_stats, f, indent=2)
            
            print(f"✅ Statistics saved: {stats_path}")
            print()
            
            return True
            
        except Exception as e:
            print(f"❌ Error saving segmented transcripts: {e}")
            return False
    
    def _display_summary(self):
        """Display segmentation summary"""
        print("="*60)
        print("📊 SEGMENTATION SUMMARY")
        print("="*60)
        print()
        print(f"Total processed:         {self.segmentation_stats['total_processed']}")
        print(f"Successfully segmented:  {self.segmentation_stats['successfully_segmented']}")
        print(f"Failed:                  {self.segmentation_stats['failed']}")
        print()
        print(f"Avg management words:    {self.segmentation_stats['avg_management_words']:.0f}")
        print(f"Avg analyst words:       {self.segmentation_stats['avg_analyst_words']:.0f}")
        print(f"Avg management/analyst:  {self.segmentation_stats['avg_ratio']:.2f}x")
        print()
        
        # Report fallback usage
        fallback = self.segmentation_stats.get('fallback_used', 0)
        if fallback > 0:
            pct = fallback / self.segmentation_stats['total_processed'] * 100
            print(f"ℹ️  Fallback segmentation used: {fallback} transcripts ({pct:.1f}%)")
            print(f"   (No explicit Q&A section found, used speaker-based extraction)")
            print()
    
    def _log_error(self, message):
        """Log errors"""
        with open(self.log_file, 'a') as f:
            f.write(f"{datetime.now()} - ERROR: {message}\n")
    
    def run(self):
        """
        Execute complete speaker segmentation workflow
        """
        # Segment transcripts
        segmented_transcripts = self.segment_all_transcripts()
        
        if segmented_transcripts is None:
            print("❌ Segmentation failed")
            return False
        
        # Save results
        success = self.save_segmented_transcripts(segmented_transcripts)
        
        if success:
            print("="*60)
            print("✅ PHASE 2B COMPLETE")
            print("="*60)
            print()
            print(f"📁 Segmented data saved to: {self.output_dir}")
            print(f"📝 Log saved to: {self.log_file}")
            print()
            print("✅ Ready for Phase 2C: Financial Data Normalization")
            print()
        
        return success


def main():
    """Main execution"""
    import numpy as np  # Import here for stats
    segmenter = SpeakerSegmenter()
    success = segmenter.run()
    return success


if __name__ == "__main__":
    main()
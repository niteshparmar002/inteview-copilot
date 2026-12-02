"""Real-time pipeline plumbing shared by transcription and the live copilot.

    status.py            separate status events per stage + a snapshot
    transcript_store.py  ordered, de-duplicated transcript (incl. mic echo of the interviewer)
    frames.py            per-source frame ordering / de-duplication before VAD
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class SocialPostInput(BaseModel):
    post_id: str | None = None
    user_type: str | None = None
    platform: str = Field(min_length=1)
    post: str = Field(min_length=1)
    comment: str | None = None
    mention: str | None = None
    likes: int | None = 0
    shares: int | None = 0
    hashtags: str | None = None
    lead_score: int | None = Field(default=None, ge=0, le=100)
    expected_category: str | None = None
    expected_sentiment: str | None = None

    @field_validator("post", "comment", "mention", "hashtags", mode="before")
    @classmethod
    def empty_string_to_none_for_optional(cls, value):
        if value is None:
            return value
        if isinstance(value, str):
            value = value.strip()
        return value

    @property
    def combined_text(self) -> str:
        parts = [self.post, self.comment, self.mention, self.hashtags]
        return "\n".join([part for part in parts if part])

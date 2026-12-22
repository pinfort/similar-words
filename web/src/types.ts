export interface Token {
  id: number;
  text: string;
  used: boolean;
}

export interface Match {
  rank: number;
  word: string;
  token: string;
  token_id: number;
  score: number;
  /** 地図での方向。真上が0、時計回りに1で一周。地図に出さない候補は null */
  direction: number | null;
}

export interface SearchResult {
  query: string;
  tokens: Token[];
  results: Match[];
}
